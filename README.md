# 11 · Earthquake catalog activity ranking

**Interview pitch:** Can past recorded seismic activity identify grid cells that contain a disproportionate share of later catalog events? This is a retrospective spatial ranking MVP, **not a predictor of earthquake dates, magnitudes, locations, or actual seismic hazard/risk**. Physical hazard and loss estimation need much more than event counts.

## Architecture

```mermaid
flowchart LR
    A[Seeded synthetic CSV] --> C[Parse and audit]
    B[Local USGS CSV or opt-in API] --> C
    C --> D[Filter and bin into 30 cells]
    D --> E[Earlier interval: train counts]
    D --> F[Later interval: held-out counts]
    E --> G[Rank by count, select top K]
    G --> H[Capture and uniform baseline]
    F --> H
    H --> I[Terminal bars and provenance]
```

## Setup and run

Python 3.11+; verified on **3.14.6**. Standard library only; no install, keys, services, or data downloads required for the sample. Run from this directory:

```powershell
python -B demo.py --sample
python -B -m unittest discover -v
```

Real-data integration is opt-in; a failure never silently falls back to synthetic data.

```powershell
# A local CSV exported from the USGS catalog (change filename/dates to fit).
python -B demo.py --csv catalog.csv --start 2022-01-01 --split 2024-01-01 --end 2025-01-01
# A bounded public catalog request; internet needed, no API key.
python -B demo.py --usgs --start 2024-01-01 --split 2024-02-01 --end 2024-03-01
```

- Source: [USGS Earthquake Catalog API documentation](https://earthquake.usgs.gov/fdsnws/event/1/). CSV must contain `id,time,latitude,longitude,mag`; `type` is optional (if present, only earthquake rows qualify). Live mode requests earthquakes, records the actual URL and UTC retrieval time, and refuses a possibly truncated 20,000-row response. A 30-second request timeout and 15 MB response cap bound the smoke test. Local mode records the supplied path; all modes print the SHA-256 of input bytes. USGS revisions can change subsequent query results.
- Fixed illustrative western-US rectangle: latitude [32,42), longitude [-126,-114); 2° × 2° cells, default M ≥ 3 and top 6. Dates are UTC half-open intervals; events exactly on the split are test events. Invalid, filtered and repeated IDs are audited; first eligible duplicate wins. Source completeness and local file origin are not independently verified.
- Synthetic mode fabricates 750 rows from seed 11 with persistent clusters and no real event locations or IDs. The data was designed to demonstrate the pipeline, not validate it seismologically.

## Method and actual test evidence

Fit: sort all grid cells by earlier event count (deterministic coordinate tie-break). Freeze the top K, then compute the fraction of **later events** in those cells. A uniformly random K-of-30 selection has expected capture K/30, without relying on a lucky random draw. Lift = observed capture / expected uniform capture. The number of selected cells with at least one later event is a secondary check, not a probability forecast.

Observed on the default synthetic demo (see raw `evidence.txt`):

| Metric | Measured |
|---|---:|
| Eligible train / holdout events | 350 / 173 |
| Top-6 holdout event capture | 141/173 = 81.5% |
| Uniform top-6 expected capture | 20.0% |
| Capture lift | 4.08× |
| Selected cells with later events | 5/6 |
| Row audit | 750 rows; 227 filtered; 0 invalid/duplicate |

**8/8 unittest tests passed** and sample demo exited 0 on Python 3.14.6. Tests exercise boundary/split dates, deduplication, row filters, no test-data ranking leakage, schema/empty-window errors, seed repeatability, URL construction, bounded HTTP with a stub, and local CSV CLI/provenance using fabricated fixtures. See `evidence.txt` for commands, outputs and exit codes; the HTTP stub is not evidence of a live API response.

Optional live smoke test (`--usgs --start 2024-01-01 --split 2024-02-01 --end 2024-03-01`) exited 2 with DNS resolution error `[Errno 11001] getaddrinfo failed` on this host. Live integration remains unverified; no real catalog results are claimed. Retry from a network-enabled shell.

## Limitations, cost, tradeoffs

- Counts measure reported catalog activity, not ground shaking, exposed populations, vulnerability, or recurrence probability; reporting completeness, station density, aftershock clusters, unequal cell area and magnitude thresholds affect scores. No fault model, declustering, ground-motion model, spatial uncertainty or geographic validation. Never use this for alerts, emergency decisions, or insurance pricing.
- The synthetic pattern deliberately persists across time, so its high lift is not real-world evidence. A single time split is only a demonstration; real evaluation would use multiple prespecified windows and compare stronger spatial baselines.
- $0 API/service cost for offline mode; optional public API needs connectivity. CPU-only, no model or database: one scan over catalog rows plus sorting 30 cells, memory dominated by raw input and unique IDs. Local CSV should be moderate sized; real requests are capped rather than silently paginated. No dependency installation or dashboard server; compact terminal bars are portable and honest.

## 30-second demo

1. Run `python -B demo.py --sample` and point out the SYNTHETIC label, SHA-256, and earlier/later cutoff.
2. Show the ranked cell bars and held-out capture versus the 20% uniform expectation. Explain that ranks use *only* earlier counts.
3. Run `python -B -m unittest discover -v`. Mention the optional real USGS path, but do not describe synthetic lift as real hazard accuracy.
