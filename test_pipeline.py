"""Offline tests for the catalog pipeline. Inputs are small fabricated fixtures."""
import io
import json
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_experiment import DERIVED, experiment, load, split_targets
from seismic import catalog as cat
from seismic import features as F
from seismic import metrics as M
from seismic import models

HERE = Path(__file__).resolve().parent


def fixture_rows():
    return pd.read_csv(io.StringIO(
        "id,time,latitude,longitude,mag,type\n"
        "a,2001-01-05T00:00:00.000Z,34.1,-118.2,2.6,earthquake\n"
        "b,2001-01-09T00:00:00.000Z,34.2,-118.3,3.4,earthquake\n"
        "b,2001-01-09T00:00:00.000Z,34.2,-118.3,3.4,earthquake\n"
        "c,2001-02-01T00:00:00.000Z,41.9999,-114.0001,3.0,earthquake\n"
        "d,2001-02-01T00:00:00.000Z,42.0,-118.0,4.0,earthquake\n"
        "e,2001-02-01T00:00:00.000Z,35.0,-118.0,2.4,earthquake\n"
        "f,2001-02-01T00:00:00.000Z,35.0,-118.0,4.0,quarry blast\n"
        "g,not-a-date,35.0,-118.0,4.0,earthquake\n"
        "h,2026-12-01T00:00:00.000Z,35.0,-118.0,4.0,earthquake\n"))


def synthetic_cubes(months=120, seed=3):
    """Poisson activity with a fixed spatial pattern; not real seismicity."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.3, 0.6, (cat.N_ROWS, cat.N_COLS))
    n25 = rng.poisson(rate, (months, cat.N_ROWS, cat.N_COLS)).astype(float)
    n30 = rng.binomial(n25.astype(int), 0.3).astype(float)
    return {"n25": n25, "n30": n30, "max_mag": np.where(n25 > 0, 2.5 + (n30 > 0), 0.0)}


class CatalogPipelineTests(unittest.TestCase):
    def test_clean_audits_every_row(self):
        events, audit = cat.clean(fixture_rows())
        self.assertEqual(events["id"].tolist(), ["a", "b", "c"])
        self.assertEqual(audit, dict(input_rows=9, invalid=1, filtered=4, duplicate_ids=1, kept=3))
        with self.assertRaises(ValueError):
            cat.clean(pd.DataFrame({"id": []}))

    def test_grid_and_aggregate(self):
        self.assertEqual((cat.N_ROWS, cat.N_COLS), (20, 22))
        self.assertEqual(cat.cell_index(32.0, -125.0), (0, 0))
        self.assertEqual(cat.cell_index(41.9999, -114.0001), (19, 21))
        self.assertIsNone(cat.cell_index(42.0, -118.0))
        table = cat.aggregate(cat.clean(fixture_rows())[0])
        self.assertEqual(table[["n25", "n30"]].to_numpy().tolist(), [[2, 1], [1, 1]])
        cubes = cat.to_cubes(table, cat.month_labels())
        self.assertEqual(cubes["n25"].shape, (323, 20, 22))
        self.assertEqual(cubes["n25"].sum(), 3)

    def test_fetch_paginates_until_a_short_page(self):
        urls = []

        def getter(url):
            urls.append(url)
            offset = int(parse_qs(urlparse(url).query)["offset"][0])
            return b"id,time\n" + b"x,y\n" * (2 if offset < 5 else 1)

        pages = cat.fetch_window("2001-01-01", "2002-01-01", getter=getter, page_limit=2, delay=0)
        self.assertEqual([p[2] for p in pages], [2, 2, 1])
        self.assertEqual([parse_qs(urlparse(u).query)["offset"][0] for u in urls], ["1", "3", "5"])

    def test_http_retries_only_transient_errors(self):
        calls = []

        def flaky(request, timeout):
            calls.append(request.full_url)
            if len(calls) < 2:
                raise URLError("temporary")
            return io.BytesIO(b"ok")

        self.assertEqual(cat.http_get("https://example.invalid/x", pause=0, opener=flaky), b"ok")
        self.assertEqual(len(calls), 2)

        def bad_request(request, timeout):
            calls.append("bad")
            raise HTTPError(request.full_url, 400, "bad", {}, None)

        with self.assertRaises(HTTPError):
            cat.http_get("https://example.invalid/x", pause=0, opener=bad_request)
        self.assertEqual(calls.count("bad"), 1)

    def test_completeness_estimate(self):
        counts = {1.0: 100, 1.5: 90, 2.0: 40, 2.5: 10}
        self.assertEqual(cat.completeness_magnitude(counts), 1.5)


class LeakageAndMetricTests(unittest.TestCase):
    def test_features_ignore_target_and_later_months(self):
        cubes = synthetic_cubes(40)
        before = F.build(cubes, [30])
        changed = {k: v.copy() for k, v in cubes.items()}
        for cube in changed.values():
            cube[30:] = 99
        np.testing.assert_array_equal(before, F.build(changed, [30]))
        self.assertEqual(F.build(cubes, [40]).shape, (440, len(F.FEATURES)))  # next month
        with self.assertRaises(ValueError):
            F.build(cubes, [0])

    def test_months_since_last_event(self):
        cubes = {k: np.zeros((6, 2, 2)) for k in ("n25", "n30", "max_mag")}
        cubes["n30"][1, 0, 0] = cubes["n30"][3, 0, 0] = 1
        since = F.build(cubes, [5])[:, F.FEATURES.index("since_m30")]
        self.assertEqual(since.tolist(), [2, 5, 5, 5])

    def test_baselines_use_only_past_months(self):
        cubes = synthetic_cubes(48)
        for factory in (models.Constant, models.Persistence, models.HistoricalRate,
                        lambda: models.HistoricalRate(sigma=0.5, window=12)):
            model = factory().fit(cubes, list(range(12, 30)))
            before = model.predict(cubes, [30])
            changed = {k: v.copy() for k, v in cubes.items()}
            changed["n30"][30:] = 7
            np.testing.assert_allclose(before, model.predict(changed, [30]))

    def test_split_order_enforced(self):
        months = cat.month_labels()
        targets = split_targets(months)
        self.assertLess(max(targets["train"]), min(targets["validation"]))
        self.assertLess(max(targets["validation"]), min(targets["test"]))
        with self.assertRaises(ValueError):
            split_targets(months, {"train": ("2010-01", "2015-12"),
                                   "validation": ("2015-01", "2016-12"),
                                   "test": ("2017-01", "2017-12")})

    def test_topk_ties_get_expected_credit(self):
        self.assertEqual(M.topk_hits([1, 0, 0, 0], [0.5] * 4, 2), 0.5)
        self.assertEqual(M.topk_hits([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.1], 2), 1)
        self.assertEqual(M.topk_hits([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.1], 3), 1.5)
        with self.assertRaises(ValueError):
            M.topk_hits([1], [1.0], 2)

    def test_end_to_end_on_synthetic_activity(self):
        months = pd.period_range("2000-01", periods=120, freq="M")
        splits = {"train": ("2002-01", "2006-12"), "validation": ("2007-01", "2007-12"),
                  "test": ("2008-01", "2009-12")}
        with threadpool_limits(2):  # thread contention slows this badly on a busy machine
            result = experiment(synthetic_cubes(), months, splits=splits, ks=(10, 44))[0]
        methods = result["methods"]
        self.assertIn(result["comparison"]["best_model"], ("logistic_regression", "gradient_boosting"))
        self.assertLess(methods["long_term_rate"]["test"]["log_loss"],
                        methods["base_rate"]["test"]["log_loss"])
        self.assertGreater(methods["long_term_rate"]["test"]["hit_rate_top44"], 44 / 440)


class CommittedArtifactTests(unittest.TestCase):
    def test_derived_data_matches_provenance_and_results(self):
        cubes, months, provenance = load()  # raises on a hash mismatch
        self.assertEqual(int(cubes["n25"].sum()), provenance["cleaning_audit"]["kept"])
        events = pd.read_csv(DERIVED / "events_m30.csv.gz")
        self.assertEqual(int(cubes["n30"].sum()), len(events))
        result = json.loads((HERE / "results" / "metrics.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(HERE / "results" / "test_predictions.csv.gz")
        targets = split_targets(months)["test"]
        np.testing.assert_array_equal(predictions["observed"], F.labels(cubes, targets))
        best = result["comparison"]["best_model"]
        scored = M.evaluate(predictions["observed"], predictions[best], 440, (22,))
        self.assertAlmostEqual(scored["log_loss"],
                               result["methods"][best]["test"]["log_loss"], places=3)


if __name__ == "__main__":
    unittest.main()
