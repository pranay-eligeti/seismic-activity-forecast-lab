"""Download the USGS catalog and write the small derived tables plus provenance.

Raw API responses stay in data/raw/ (git-ignored). Run again to refresh; USGS
revises the catalog, so later downloads can differ slightly.

    python fetch_data.py               # download (reuses files already in data/raw)
    python fetch_data.py --refresh     # download everything again
"""
import argparse
import io
import json
import time
from pathlib import Path

import pandas as pd

from seismic import catalog as cat

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
MC_PERIODS = [("2000-01-01", "2005-01-01"), ("2012-01-01", "2017-01-01"),
              ("2022-01-01", "2026-12-01")]
MC_THRESHOLDS = [round(0.5 + 0.25 * i, 2) for i in range(13)]  # 0.50 .. 3.50


def windows():
    years = range(int(cat.START[:4]), int(cat.END[:4]) + 1)
    for year in years:
        start = max(f"{year}-01-01", cat.START)
        end = min(f"{year + 1}-01-01", cat.END)
        if start < end:
            yield year, start, end


def download(refresh):
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for year, start, end in windows():
        key = str(year)
        cached = manifest.get(key)
        if not refresh and cached and all((RAW / p["file"]).exists()
                                          and cat.sha256((RAW / p["file"]).read_bytes()) == p["sha256"]
                                          for p in cached["pages"]):
            continue
        pages = []
        for number, (url, raw, rows) in enumerate(cat.fetch_window(start, end), 1):
            name = f"usgs_{year}_p{number}.csv"
            (RAW / name).write_bytes(raw)
            pages.append(dict(file=name, url=url, rows=rows, sha256=cat.sha256(raw)))
        time.sleep(1.0)
        expected = cat.count_events(start, end, cat.MIN_MAG)
        got = sum(p["rows"] for p in pages)
        if got != expected:
            raise SystemExit(f"{year}: downloaded {got} rows but the count API reports {expected}")
        manifest[key] = dict(start=start, end=end, retrieved_utc=cat.utc_now(),
                             count_api=expected, pages=pages)
        manifest_path.write_text(json.dumps(manifest, indent=1))
        print(f"{year}: {got} events, {len(pages)} page(s)")
        time.sleep(1.0)
    return manifest


def completeness():
    out = []
    for start, end in MC_PERIODS:
        cumulative = {}
        for threshold in MC_THRESHOLDS:
            cumulative[threshold] = cat.count_events(start, end, threshold)
            time.sleep(0.4)
        out.append(dict(start=start, end_exclusive=end,
                        cumulative_counts={f"{k:.2f}": v for k, v in cumulative.items()},
                        mc_max_curvature=cat.completeness_magnitude(cumulative)))
        print(f"completeness {start[:4]}-{end[:4]}: Mc(maxc) = {out[-1]['mc_max_curvature']}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    manifest = download(args.refresh)
    frames = [pd.read_csv(io.BytesIO((RAW / page["file"]).read_bytes()))
              for year in sorted(manifest) for page in manifest[year]["pages"]]
    events, audit = cat.clean(pd.concat(frames, ignore_index=True))
    DERIVED.mkdir(parents=True, exist_ok=True)
    cell_month = cat.aggregate(events)
    larger = events.loc[events["mag"] >= cat.TARGET_MAG, ["time", "latitude", "longitude", "mag"]].copy()
    larger["time"] = larger["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    larger[["latitude", "longitude"]] = larger[["latitude", "longitude"]].round(3)
    files = {
        "cell_month.csv.gz": dict(sha256=cat.write_csv_gz(cell_month, DERIVED / "cell_month.csv.gz"),
                                  rows=len(cell_month)),
        "events_m30.csv.gz": dict(sha256=cat.write_csv_gz(larger, DERIVED / "events_m30.csv.gz"),
                                  rows=len(larger)),
    }
    provenance = dict(
        source="USGS ANSS Comprehensive Earthquake Catalog (ComCat), FDSN event web service",
        source_url=cat.QUERY_API,
        query=cat.params(cat.START, cat.END, format="csv", orderby="time-asc", limit=cat.PAGE_LIMIT),
        note="Downloaded in yearly windows; each window's row count was checked against the count API.",
        retrieved_utc=sorted(v["retrieved_utc"] for v in manifest.values())[-1],
        cleaning_audit=audit,
        magnitude_types=events["magType"].fillna("unknown").value_counts().to_dict()
        if "magType" in events else {},
        review_status=events["status"].fillna("unknown").value_counts().to_dict()
        if "status" in events else {},
        raw_files=[dict(file=p["file"], url=p["url"], rows=p["rows"], sha256=p["sha256"])
                   for year in sorted(manifest) for p in manifest[year]["pages"]],
        derived_files=files,
        completeness=completeness(),
    )
    (DERIVED / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")
    print(json.dumps(dict(audit=audit, derived=files), indent=1))


if __name__ == "__main__":
    main()
