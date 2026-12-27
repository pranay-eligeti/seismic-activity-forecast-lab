# Seismic activity forecast lab

**Question:** given only the earthquakes already recorded, which parts of California and Nevada are
most likely to record at least one M≥3.0 event next month, and does a learned model rank them better
than simple historical rates?

> **This is an experimental historical-activity (hazard proxy) model. It is not earthquake
> prediction and not a warning system.** It cannot say when, where or how large a future earthquake
> will be. For hazard information use the USGS and your state geological survey.

Intended use: a worked example of leakage-safe spatio-temporal forecasting with honest baselines.

## Architecture

```mermaid
flowchart LR
    A[USGS ComCat FDSN API] -->|yearly windows, count check| B[data/raw, not committed]
    B --> C[Clean, dedupe, grid 0.5 deg]
    C --> D[data/derived + provenance.json]
    D --> E[Features from months before t]
    E --> F[Baselines and models]
    F -->|select on 2018-2021| G[Refit on 2005-2021]
    G -->|score once on 2022-2026| H[results: metrics, predictions, maps]
    H --> I[Streamlit dashboard]
```

## Data

| Item | Value |
|---|---|
| Source | [USGS ComCat, FDSN event service](https://earthquake.usgs.gov/fdsnws/event/1/) |
| Query | `eventtype=earthquake`, M≥2.5, 32–42 N, 125–114 W, 2000-01-01 to 2026-11-30 |
| Retrieved | 2026-12-27 (UTC) |
| Events | 40,231 (0 invalid, 0 duplicate ids); 39,441 reviewed, 790 automatic |
| Committed | cell-month counts (13,139 rows) and M≥3 events (12,534 rows), SHA-256 in `data/derived/provenance.json` |

Each yearly download was checked against the API's `count` endpoint. Raw CSVs are not committed;
`provenance.json` lists every request URL, row count and hash. USGS revises the catalog, so a later
download can differ.

**Magnitude completeness.** A maximum-curvature estimate over the whole box gives about 1.0
(2000–2004), 0.5 (2012–2016) and 0.75 (2022–2026), well below the 2.5 floor. That estimate is
dominated by the dense California network and tends to be optimistic; offshore Mendocino, Mexico
and remote Nevada are less completely recorded. Magnitude types are also mixed (ml, md, mw and others).

## Method

- **Unit:** 440 cells of 0.5°; one forecast per cell per calendar month.
- **Label:** at least one M≥3.0 event in the cell in that month (3.6% of test cell-months).
- **Splits (chronological):** train 2005-01 to 2017-12, validation 2018-01 to 2021-12,
  test 2022-01 to 2026-11. 2000–2004 is feature history only.
- **Leakage control:** features and baselines for month *t* read months before *t* only (tested by
  altering later months and requiring identical outputs). Settings are chosen on validation; the
  chosen methods are refit on train plus validation and scored on the test months.
- **Rolling forecast:** each test month may use everything observed before it.
- **Baselines:** constant base rate, persistence (last month), 12-month rate, long-term rate,
  spatially smoothed long-term rate.
- **Models:** logistic regression and histogram gradient boosting on 14 count, recency,
  neighbourhood and position features.

## Results (test: 59 months, 933 positive cell-months)

Reproduce with `python run_experiment.py`; raw output is in [`results/metrics.json`](results/metrics.json).

| Method | Log loss | Brier | ROC AUC | PR AUC | Hit@10 | Hit@22 | Hit@44 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base rate | 0.1548 | 0.0346 | 0.500 | 0.036 | 0.023 | 0.050 | 0.100 |
| Persistence (last month) | 0.1423 | 0.0328 | 0.616 | 0.094 | 0.166 | 0.271 | 0.310 |
| Recent 12 months | 0.1187 | 0.0296 | 0.822 | 0.253 | 0.251 | 0.418 | 0.582 |
| Long-term rate | 0.1122 | 0.0296 | 0.888 | 0.279 | 0.241 | 0.374 | 0.573 |
| Smoothed long-term rate | 0.1121 | 0.0296 | 0.889 | 0.279 | 0.241 | 0.372 | 0.574 |
| Logistic regression | 0.1088 | 0.0286 | 0.896 | 0.321 | **0.275** | 0.436 | 0.623 |
| Gradient boosting | **0.1064** | **0.0282** | **0.902** | **0.336** | 0.269 | **0.458** | **0.624** |

Hit@k is the share of all positive cell-months that fell in that month's k highest-ranked cells
(ties get expected credit). Random choice gives 0.023, 0.050 and 0.100.

**How much better is it, really?** Gradient boosting (chosen on validation) lowers test log loss by
0.0058 against the best validation baseline (month-bootstrap 95% interval 0.0041 to 0.0075), about
5%. On ranking the gain is modest: against the strongest ranking baseline on test (the 12-month
rate), hit@22 goes from 0.418 to 0.458 and hit@10 from 0.251 to 0.269. Most of the skill is simply
"earthquakes recur where they have been recorded before".

![Observed activity and mean forecast](results/map_test.png)

![Top-k hit rate](results/hit_rate_curve.png)

## Setup and run

Python 3.11. No keys or accounts. The committed derived data is enough for everything except
refreshing the download.

```bash
pip install -r requirements.txt
python -m unittest discover -v      # offline tests
python run_experiment.py            # several minutes on CPU
streamlit run app.py                # dashboard
python fetch_data.py                # optional: download the catalog again from USGS
```

`demo.py` is the original standard-library ranking demo (synthetic by default, `--usgs` or `--csv`
for real input). See [DEMO.md](DEMO.md) for a 30-second walkthrough.

## Trade-offs

- Monthly 0.5° cells keep positives frequent enough to score while still being readable on a map;
  finer cells or weekly steps would be much sparser.
- Gradient boosting over a neural point-process model: small data, CPU only, easy to audit.
- The established approach in seismology (ETAS, smoothed seismicity with declustering) is not
  implemented. The smoothed-rate baseline is only a simple version, so beating it says nothing about
  operational forecasting models.

## Limitations

- No declustering: aftershock sequences (for example Ridgecrest 2019, in the validation years)
  drive both features and labels, so much of the short-term skill is aftershock persistence.
- Predicts the occurrence of a recorded M≥3 event, not ground shaking, damage or risk. No faults,
  geodesy or ground-motion model. M≥3 is mostly harmless; this says nothing about large earthquakes.
- One test period and one region. Cells are equal in degrees, not in area.
- The bootstrap resamples months as if independent; aftershock sequences span months, so the
  interval is probably too narrow.
- Past months come from the catalog as revised by the retrieval date, not as it stood at the time,
  so a live forecast would have had less accurate inputs.
- Probabilities are calibrated only on average (mean predicted 0.0359, observed 0.0359); per-bin
  calibration was not examined.
- The `next_month_ranking` entry in the results is unverified.

Data courtesy of the U.S. Geological Survey.
