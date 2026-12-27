import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from demo import CELLS, evaluate, fetch_catalog, grid_cell, parse_catalog, query_url, sample_csv, utc


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.start, self.split, self.end = map(utc, ("2022-01-01", "2024-01-01", "2025-01-01"))

    def test_grid_half_open(self):
        self.assertEqual(grid_cell(32, -126), (32, -126))
        self.assertEqual(grid_cell(34, -124), (34, -124))
        self.assertIsNone(grid_cell(42, -120))
        self.assertIsNone(grid_cell(35, -114))
        self.assertEqual(len(CELLS), 30)

    def test_split_filters_duplicates_and_invalid(self):
        raw = b"""id,time,latitude,longitude,mag,type
a,2022-01-01T00:00:00Z,33,-125,3,earthquake
b,2024-01-01T00:00:00Z,33,-125,4,earthquake
b,2024-01-01T00:00:00Z,33,-125,4,earthquake
c,2025-01-01T00:00:00Z,33,-125,4,earthquake
d,2024-02-01T00:00:00Z,33,-125,2,earthquake
e,2024-02-01T00:00:00Z,33,-125,4,quarry blast
f,2024-02-01T00:00:00Z,nan,-125,4,earthquake
"""
        train, test, stats = parse_catalog(raw, self.start, self.split, self.end, 3)
        self.assertEqual(train, {(32, -126): 1})
        self.assertEqual(test, {(32, -126): 1})
        self.assertEqual(stats, dict(rows=7, invalid=1, filtered=3, duplicates=1))

    def test_ranking_uses_only_train(self):
        a, b = CELLS[:2]
        result = evaluate(Counter({a: 8, b: 2}), Counter({a: 1, b: 99}), 1)
        self.assertEqual(result["top"], [a])
        self.assertEqual(result["capture"], .01)
        self.assertAlmostEqual(result["uniform"], 1 / 30)

    def test_reject_missing_schema_and_empty_split(self):
        with self.assertRaises(ValueError):
            parse_catalog(b"a,b\n1,2", self.start, self.split, self.end, 3)
        with self.assertRaises(ValueError):
            evaluate(Counter(), Counter({CELLS[0]: 1}))

    def test_cli_reports_hostile_csv_without_traceback(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "hostile.csv"
            path.write_text('id,time,latitude,longitude,mag\n"' + "x" * 200_000 + '"\n', encoding="utf-8")
            run = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("demo.py")),
                                  "--csv", str(path)], text=True, capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertNotIn("Traceback", run.stderr)

    def test_out_of_range_timestamp_is_counted_invalid(self):
        raw = b"id,time,latitude,longitude,mag\na,9999-12-31T23:00:00-05:00,33,-125,3\n"
        self.assertEqual(parse_catalog(raw, self.start, self.split, self.end, 3)[2]["invalid"], 1)

    def test_sample_is_deterministic(self):
        raw = sample_csv(self.start, self.end)
        self.assertEqual(raw, sample_csv(self.start, self.end))
        train, test, stats = parse_catalog(raw, self.start, self.split, self.end, 3)
        self.assertEqual(stats["rows"], 750)
        self.assertEqual(sum(train.values()) + sum(test.values()) + stats["filtered"], 750)
        self.assertGreater(evaluate(train, test)["capture"], 0)

    def test_usgs_query_is_bounded(self):
        url = urlparse(query_url(self.start, self.end, 3))
        q = parse_qs(url.query)
        self.assertEqual(url.netloc, "earthquake.usgs.gov")
        self.assertEqual(q["format"], ["csv"])
        self.assertEqual(q["eventtype"], ["earthquake"])
        self.assertEqual(q["limit"], ["20000"])
        self.assertEqual(q["minlatitude"], ["32"])

    def test_http_transport_bounds_with_stub(self):
        url = query_url(self.start, self.end, 3)
        with patch("demo.urlopen", return_value=io.BytesIO(b"csv")) as transport:
            self.assertEqual(fetch_catalog(url), b"csv")
            transport.assert_called_once_with(url, timeout=30)
        with patch("demo.MAX_BYTES", 3), patch("demo.urlopen", return_value=io.BytesIO(b"oversize")):
            with self.assertRaises(ValueError):
                fetch_catalog(url)

    def test_local_csv_cli_provenance(self):
        # Fabricated fixture exercises the real-format CLI, not a real USGS retrieval.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "fixture.csv"
            raw = sample_csv(self.start, self.end)
            path.write_bytes(raw)
            run = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("demo.py")),
                                  "--csv", str(path)], text=True, capture_output=True, check=True)
            self.assertIn("User-supplied USGS-format CSV", run.stdout)
            self.assertIn(hashlib.sha256(raw).hexdigest(), run.stdout)
            self.assertIn("holdout event capture", run.stdout)


if __name__ == "__main__":
    unittest.main()
