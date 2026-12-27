"""USGS FDSN event download, cleaning and space-time gridding."""
import csv
import gzip
import hashlib
import io
import math
import time
from collections import Counter
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

QUERY_API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
COUNT_API = "https://earthquake.usgs.gov/fdsnws/event/1/count"
USER_AGENT = "seismic-activity-forecast-lab/1.0 (research demo)"

# California, Nevada and adjacent offshore. Half-open on the upper edges.
LAT_RANGE = (32.0, 42.0)
LON_RANGE = (-125.0, -114.0)
STEP = 0.5
N_ROWS = int(round((LAT_RANGE[1] - LAT_RANGE[0]) / STEP))
N_COLS = int(round((LON_RANGE[1] - LON_RANGE[0]) / STEP))
MIN_MAG = 2.5       # catalog floor
TARGET_MAG = 3.0    # label: at least one M >= 3.0 in the cell-month
START = "2000-01-01"
END = "2026-12-01"  # exclusive
PAGE_LIMIT = 20000
MAX_BYTES = 20_000_000


def params(start, end, min_mag=MIN_MAG, **extra):
    base = dict(starttime=start, endtime=end, minlatitude=LAT_RANGE[0],
                maxlatitude=LAT_RANGE[1], minlongitude=LON_RANGE[0],
                maxlongitude=LON_RANGE[1], minmagnitude=min_mag,
                eventtype="earthquake")
    base.update(extra)
    return base


def url_for(api, query):
    return api + "?" + urlencode(query)


def http_get(url, retries=3, pause=5.0, opener=urlopen):
    """GET with a size cap and a small, polite retry on transient failures."""
    for attempt in range(1, retries + 1):
        try:
            with opener(Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Response exceeds the byte cap; use a narrower time window.")
            return raw
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
        except (URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(pause * attempt)


def data_rows(raw):
    return sum(1 for _ in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def fetch_window(start, end, getter=http_get, page_limit=PAGE_LIMIT, delay=1.0):
    """All pages for one [start, end] window. Returns a list of (url, bytes, rows)."""
    pages, offset = [], 1
    while True:
        url = url_for(QUERY_API, params(start, end, format="csv", orderby="time-asc",
                                        limit=page_limit, offset=offset))
        raw = getter(url)
        rows = data_rows(raw)
        pages.append((url, raw, rows))
        if rows < page_limit:
            return pages
        offset += page_limit
        time.sleep(delay)


def count_events(start, end, min_mag, getter=http_get):
    return int(getter(url_for(COUNT_API, params(start, end, min_mag))).decode().strip())


def clean(frame, start=START, end=END, min_mag=MIN_MAG):
    """Validate, filter and de-duplicate raw USGS CSV rows. Returns (events, audit)."""
    needed = {"id", "time", "latitude", "longitude", "mag"}
    if not needed.issubset(frame.columns):
        raise ValueError("Expected USGS CSV columns: " + ", ".join(sorted(needed)))
    audit = Counter(input_rows=len(frame))
    df = frame.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce", format="ISO8601")
    for col in ("latitude", "longitude", "mag"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = df["id"].notna() & df["time"].notna()
    for col in ("latitude", "longitude", "mag"):
        valid &= np.isfinite(df[col])
    audit["invalid"] = int((~valid).sum())
    df = df[valid]
    keep = ((df["latitude"] >= LAT_RANGE[0]) & (df["latitude"] < LAT_RANGE[1])
            & (df["longitude"] >= LON_RANGE[0]) & (df["longitude"] < LON_RANGE[1])
            & (df["mag"] >= min_mag)
            & (df["time"] >= pd.Timestamp(start, tz="UTC"))
            & (df["time"] < pd.Timestamp(end, tz="UTC")))
    if "type" in df.columns:
        keep &= df["type"].eq("earthquake")
    audit["filtered"] = int((~keep).sum())
    df = df[keep]
    audit["duplicate_ids"] = int(df["id"].duplicated().sum())
    df = df.drop_duplicates("id").sort_values(["time", "id"]).reset_index(drop=True)
    audit["kept"] = len(df)
    return df, dict(audit)


def cell_index(lat, lon):
    """(row, col) of the grid cell, or None outside the half-open region."""
    if not (LAT_RANGE[0] <= lat < LAT_RANGE[1] and LON_RANGE[0] <= lon < LON_RANGE[1]):
        return None
    return (min(int(math.floor((lat - LAT_RANGE[0]) / STEP)), N_ROWS - 1),
            min(int(math.floor((lon - LON_RANGE[0]) / STEP)), N_COLS - 1))


def month_labels(start=START, end=END):
    return pd.period_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="M")


def aggregate(events):
    """Sparse cell-month table: counts above each threshold and the largest magnitude."""
    cells = [cell_index(a, b) for a, b in zip(events["latitude"], events["longitude"])]
    table = pd.DataFrame({
        "month": events["time"].dt.strftime("%Y-%m"),
        "row": [c[0] for c in cells],
        "col": [c[1] for c in cells],
        "mag": events["mag"].to_numpy(),
    })
    table["m30"] = (table["mag"] >= TARGET_MAG).astype(int)
    grouped = table.groupby(["month", "row", "col"], as_index=False).agg(
        n25=("mag", "size"), n30=("m30", "sum"), max_mag=("mag", "max"))
    return grouped.sort_values(["month", "row", "col"]).reset_index(drop=True)


def to_cubes(cell_month, months):
    """Dense (months, rows, cols) arrays; absent cell-months are zero."""
    index = {str(m): i for i, m in enumerate(months)}
    cubes = {k: np.zeros((len(months), N_ROWS, N_COLS)) for k in ("n25", "n30", "max_mag")}
    positions = cell_month["month"].map(index)
    if positions.isna().any():
        raise ValueError("cell_month table contains months outside the study period.")
    at = (positions.to_numpy(int), cell_month["row"].to_numpy(int), cell_month["col"].to_numpy(int))
    for name, cube in cubes.items():
        cube[at] = cell_month[name].to_numpy(float)
    return cubes


def write_csv_gz(frame, path):
    """Byte-reproducible gzip CSV (no timestamp in the header). Returns SHA-256."""
    text = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as handle:
        handle.write(text)
    path.write_bytes(buffer.getvalue())
    return sha256(buffer.getvalue())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def completeness_magnitude(cumulative):
    """Maximum-curvature estimate from {threshold: count of events >= threshold}.

    Returns the lower edge of the most populated magnitude bin. It is a rough
    diagnostic that commonly underestimates the true completeness magnitude.
    """
    edges = sorted(cumulative)
    if len(edges) < 2:
        raise ValueError("Need at least two thresholds.")
    bins = {lo: cumulative[lo] - cumulative[hi] for lo, hi in zip(edges, edges[1:])}
    return max(bins, key=lambda k: (bins[k], -k))
