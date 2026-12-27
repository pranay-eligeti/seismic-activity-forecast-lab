"""Chronological experiment on the committed derived tables (no network needed).

    python run_experiment.py
"""
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from seismic import catalog as cat
from seismic import features as F
from seismic import metrics as M
from seismic import models

ROOT = Path(__file__).resolve().parent
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"
KS = (10, 22, 44)  # 10 cells, about 5% and 10% of the 440 cells
SPLITS = {"train": ("2005-01", "2017-12"), "validation": ("2018-01", "2021-12"),
          "test": ("2022-01", "2026-11")}
CITIES = {"San Francisco": (37.77, -122.42), "Los Angeles": (34.05, -118.24),
          "San Diego": (32.72, -117.16), "Reno": (39.53, -119.81), "Eureka": (40.80, -124.16)}


def load():
    provenance = json.loads((DERIVED / "provenance.json").read_text(encoding="utf-8"))
    for name, info in provenance["derived_files"].items():
        if cat.sha256((DERIVED / name).read_bytes()) != info["sha256"]:
            raise SystemExit(f"{name} does not match the hash recorded in provenance.json")
    cell_month = pd.read_csv(DERIVED / "cell_month.csv.gz")
    months = cat.month_labels()
    return cat.to_cubes(cell_month, months), months, provenance


def split_targets(months, splits=SPLITS):
    index = {str(m): i for i, m in enumerate(months)}
    out = {name: list(range(index[a], index[b] + 1)) for name, (a, b) in splits.items()}
    if not (max(out["train"]) < min(out["validation"]) and max(out["validation"]) < min(out["test"])):
        raise ValueError("Splits must be chronological and non-overlapping.")
    return out


def experiment(cubes, months, splits=SPLITS, ks=KS):
    targets = split_targets(months, splits)
    n_cells = cubes["n30"][0].size
    chosen = models.select(cubes, targets["train"], targets["validation"])
    y_test = F.labels(cubes, targets["test"])
    history = targets["train"] + targets["validation"]
    table, predictions = {}, {}
    for name, info in chosen.items():
        model = info["factory"]().fit(cubes, history)  # refit on train + validation
        predictions[name] = model.predict(cubes, targets["test"])
        table[name] = dict(kind=info["kind"], settings=info["settings"],
                           validation_log_loss=info["validation_log_loss"],
                           test=M.evaluate(y_test, predictions[name], n_cells, ks))
    best_model = min((n for n in table if table[n]["kind"] == "model"),
                     key=lambda n: table[n]["validation_log_loss"])
    best_baseline = min((n for n in table if table[n]["kind"] == "baseline"),
                        key=lambda n: table[n]["validation_log_loss"])
    comparison = dict(
        best_model=best_model, best_baseline=best_baseline,
        chosen_on="validation log loss",
        test_log_loss_model_minus_baseline=M.bootstrap_difference(
            M.monthly_log_loss(y_test, predictions[best_model], n_cells),
            M.monthly_log_loss(y_test, predictions[best_baseline], n_cells)))
    y_m = y_test.reshape(-1, n_cells)
    # The baseline that is best on validation log loss is not the best at every test
    # metric, so also report the most favourable baseline per metric.
    baselines = [n for n in table if table[n]["kind"] == "baseline"]
    comparison["strongest_baseline_per_test_metric"] = {}
    for key in ["log_loss", "brier", "pr_auc"] + [f"hit_rate_top{k}" for k in ks]:
        pick = min if key in ("log_loss", "brier") else max
        name = pick(baselines, key=lambda n: table[n]["test"][key])
        comparison["strongest_baseline_per_test_metric"][key] = dict(
            baseline=name, baseline_value=table[name]["test"][key],
            model_value=table[best_model]["test"][key])
    result = dict(
        splits={k: dict(first=str(months[v[0]]), last=str(months[v[-1]]), months=len(v),
                        positive_cell_months=int(F.labels(cubes, v).sum()))
                for k, v in targets.items()},
        cells=n_cells, label=f"at least one M>={cat.TARGET_MAG} in the cell in that month",
        uniform_hit_rate={f"top{k}": k / n_cells for k in ks},
        test_months_with_positive=int((y_m.sum(axis=1) > 0).sum()),
        methods=table, comparison=comparison)
    return result, chosen, targets, predictions


def draw_map(cubes, months, targets, probability, path, title):
    """Left: observed activity in the test period. Right: mean forecast probability."""
    n_cells = cubes["n30"][0].size
    observed = F.occurrence(cubes)[targets["test"]].sum(axis=0)
    mean_p = probability.reshape(-1, n_cells).mean(axis=0).reshape(cat.N_ROWS, cat.N_COLS)
    extent = (*cat.LON_RANGE, *cat.LAT_RANGE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    panels = [(observed, f"Observed: test months with M>={cat.TARGET_MAG}", "months"),
              (mean_p, title, "mean monthly probability")]
    for ax, (grid, label, unit) in zip(axes, panels):
        shown = np.ma.masked_where(grid <= (0 if unit == "months" else 0.01), grid)
        image = ax.imshow(shown, origin="lower", extent=extent, cmap="YlOrRd", aspect=1.25)
        for name, (lat, lon) in CITIES.items():
            ax.plot(lon, lat, "k+", ms=7)
            ax.annotate(name, (lon, lat), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set(title=label, xlabel="longitude", ylabel="latitude")
        fig.colorbar(image, ax=ax, shrink=0.8, label=unit)
    fig.suptitle("Historical-activity hazard proxy (experimental; NOT an earthquake prediction)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_hit_curve(cubes, targets, predictions, names, path):
    n_cells = cubes["n30"][0].size
    y = F.labels(cubes, targets["test"]).reshape(-1, n_cells)
    ks = list(range(1, 111, 3))
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    for name in names:
        p = predictions[name].reshape(-1, n_cells)
        ax.plot(ks, [M.hit_rate(y, p, k) for k in ks], label=name.replace("_", " "))
    ax.plot(ks, [k / n_cells for k in ks], "k:", label="uniform random")
    ax.set(xlabel="cells flagged per month (of 440)", ylabel="share of positive cell-months captured",
           title="Test period top-k hit rate (2022-01 to 2026-11)", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    cubes, months, provenance = load()
    with threadpool_limits(4):  # keeps run time sane on a busy machine
        result, chosen, targets, predictions = experiment(cubes, months)
    best_model = result["comparison"]["best_model"]
    best_baseline = result["comparison"]["best_baseline"]

    n_cells = result["cells"]
    rows, cols = np.divmod(np.arange(n_cells), cat.N_COLS)
    frame = pd.DataFrame({
        "month": np.repeat([str(months[t]) for t in targets["test"]], n_cells),
        "row": np.tile(rows, len(targets["test"])), "col": np.tile(cols, len(targets["test"])),
        "observed": F.labels(cubes, targets["test"]),
    })
    for name in (best_model, best_baseline, "persistence_last_month"):
        frame[name] = np.round(predictions[name], 5)
    cat.write_csv_gz(frame, RESULTS / "test_predictions.csv.gz")

    # Ranking for the month after the catalog ends, fitted on every completed month.
    every = targets["train"] + targets["validation"] + targets["test"]
    next_month = str(months[-1] + 1)
    model = chosen[best_model]["factory"]().fit(cubes, every)
    p_next = model.predict(cubes, [len(months)])
    order = np.argsort(-p_next, kind="stable")[:20]
    result["next_month_ranking"] = dict(
        month=next_month, method=best_model,
        note="Unverified experimental ranking from past activity only. Not a prediction or warning.",
        top_cells=[dict(rank=i + 1, south=float(cat.LAT_RANGE[0] + rows[c] * cat.STEP),
                        west=float(cat.LON_RANGE[0] + cols[c] * cat.STEP),
                        probability=round(float(p_next[c]), 4)) for i, c in enumerate(order)])
    result["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                                 sklearn=sklearn.__version__)
    result["data"] = dict(retrieved_utc=provenance["retrieved_utc"],
                          events=provenance["cleaning_audit"]["kept"],
                          derived_sha256={k: v["sha256"] for k, v in provenance["derived_files"].items()})
    (RESULTS / "metrics.json").write_text(json.dumps(result, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    draw_map(cubes, months, targets, predictions[best_model], RESULTS / "map_test.png",
             f"Forecast: {best_model.replace('_', ' ')}")
    draw_hit_curve(cubes, targets, predictions,
                   dict.fromkeys([best_model, best_baseline, "persistence_last_month",
                                  "recent_12_months"]), RESULTS / "hit_rate_curve.png")

    print(f"{'method':<26}{'val LL':>8}{'test LL':>9}{'Brier':>8}{'ROC':>7}{'PR':>7}"
          + "".join(f"{'hit@' + str(k):>8}" for k in KS))
    for name, info in result["methods"].items():
        t = info["test"]
        print(f"{name:<26}{info['validation_log_loss']:>8.4f}{t['log_loss']:>9.4f}{t['brier']:>8.4f}"
              f"{t['roc_auc'] or 0:>7.3f}{t['pr_auc']:>7.3f}"
              + "".join(f"{t[f'hit_rate_top{k}']:>8.3f}" for k in KS))
    print(json.dumps(result["comparison"], indent=1))
    print(json.dumps(result["splits"]))


if __name__ == "__main__":
    main()
