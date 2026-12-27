"""Retrospective catalog activity ranking, not earthquake prediction."""
import argparse
import csv
import hashlib
import io
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
LAT, LON, STEP = (32, 42), (-126, -114), 2
CELLS = [(y, x) for y in range(*LAT, STEP) for x in range(*LON, STEP)]
FIELDS = ["id", "time", "latitude", "longitude", "mag", "type"]
LIMIT = 20_000
MAX_BYTES = 15_000_000


def utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def grid_cell(lat, lon):
    if LAT[0] <= lat < LAT[1] and LON[0] <= lon < LON[1]:
        return (LAT[0] + int((lat - LAT[0]) // STEP) * STEP,
                LON[0] + int((lon - LON[0]) // STEP) * STEP)
    return None


def sample_csv(start, end, seed=11):
    """Artificial persistent clusters; no real event IDs or actual catalog rows."""
    rng = random.Random(seed)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    writer.writeheader()
    hotspots = [(34, -118), (36, -122), (38, -120)]
    for i in range(750):
        y, x = rng.choice(hotspots if rng.random() < .72 else CELLS)
        when = start + (end - start) * rng.random()
        writer.writerow(dict(id=f"synthetic-{i}", time=when.isoformat(),
                             latitude=y + rng.random() * STEP,
                             longitude=x + rng.random() * STEP,
                             mag=round(rng.uniform(2, 5.2), 2), type="earthquake"))
    return out.getvalue().encode("utf-8")


def query_url(start, end, magnitude):
    return API + "?" + urlencode(dict(
        format="csv", starttime=start.isoformat(), endtime=end.isoformat(),
        minlatitude=LAT[0], maxlatitude=LAT[1], minlongitude=LON[0],
        maxlongitude=LON[1], minmagnitude=magnitude, eventtype="earthquake",
        limit=LIMIT, orderby="time-asc"))


def fetch_catalog(url):
    with urlopen(url, timeout=30) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Catalog exceeds byte limit; shorten the date window.")
    return raw


def parse_catalog(raw, start, split, end, magnitude):
    """Count eligible events in two time windows, retaining data-quality counts."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if not set(FIELDS[:-1]).issubset(reader.fieldnames or []):
        raise ValueError("Expected USGS CSV columns: " + ", ".join(FIELDS[:-1]))
    train, test, seen = Counter(), Counter(), set()
    stats = Counter(rows=0, invalid=0, filtered=0, duplicates=0)
    for row in reader:
        stats["rows"] += 1
        try:
            event_id = row["id"].strip()
            when = utc(row["time"])
            lat, lon, mag = (float(row[name]) for name in ("latitude", "longitude", "mag"))
            if not event_id or not all(map(math.isfinite, (lat, lon, mag))):
                raise ValueError("Invalid event")
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError("Invalid coordinates")
        except (TypeError, ValueError, AttributeError, OverflowError):
            stats["invalid"] += 1
            continue
        cell = grid_cell(lat, lon)
        if (cell is None or mag < magnitude or not start <= when < end
                or row.get("type", "earthquake") != "earthquake"):
            stats["filtered"] += 1
            continue
        if event_id in seen:
            stats["duplicates"] += 1
            continue
        seen.add(event_id)
        (train if when < split else test)[cell] += 1
    return train, test, stats


def evaluate(train, test, k=6):
    if not 1 <= k <= len(CELLS):
        raise ValueError(f"top-k must be 1..{len(CELLS)}")
    if not sum(train.values()) or not sum(test.values()):
        raise ValueError("Both periods must contain eligible events; change the window/threshold.")
    ranked = sorted(CELLS, key=lambda cell: (-train[cell], cell))
    top = ranked[:k]
    hits = sum(test[cell] for cell in top)
    return dict(top=top, train_events=sum(train.values()), test_events=sum(test.values()),
                hits=hits, capture=hits / sum(test.values()), uniform=k / len(CELLS),
                occupied=sum(test[cell] > 0 for cell in top))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Synthetic catalog (default)")
    source.add_argument("--csv", type=Path, help="Local USGS-format catalog CSV")
    source.add_argument("--usgs", action="store_true", help="Explicit live USGS request")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--split", default="2024-01-01")
    p.add_argument("--end", default="2025-01-01")
    p.add_argument("--min-mag", type=float, default=3.0)
    p.add_argument("--top-k", type=int, default=6)
    args = p.parse_args()
    try:
        start, split, end = map(utc, (args.start, args.split, args.end))
        if not start < split < end or not math.isfinite(args.min_mag):
            raise ValueError("Require start < split < end and a finite magnitude.")
        if args.usgs:
            url = query_url(start, end, args.min_mag)
            raw = fetch_catalog(url)
            provenance = f"USGS live query: {url}\nRetrieved UTC: {datetime.now(timezone.utc).isoformat()}"
        elif args.csv:
            raw = args.csv.read_bytes()
            provenance = f"User-supplied USGS-format CSV: {args.csv.resolve()} (origin not independently verified)"
        else:
            raw = sample_csv(start, end)
            provenance = "SYNTHETIC catalog (seed=11; fabricated persistent clusters)"
        train, test, stats = parse_catalog(raw, start, split, end, args.min_mag)
        if args.usgs and stats["rows"] >= LIMIT:
            raise ValueError("USGS row cap reached; shorten the date window to avoid truncation.")
        result = evaluate(train, test, args.top_k)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        p.exit(2, f"Error: {exc}\n")
    print(provenance)
    print(f"CSV SHA256: {hashlib.sha256(raw).hexdigest()}")
    print(f"Train [{start.isoformat()}, {split.isoformat()}); test [{split.isoformat()}, {end.isoformat()})")
    print(f"M >= {args.min_mag}; {len(CELLS)} fixed {STEP}-degree cells; row audit: {dict(stats)}")
    print("Rank | cell SW (lat, lon) | train count | later count")
    peak = max(train.values())
    for i, cell in enumerate(result["top"], 1):
        bar = "#" * round(20 * train[cell] / peak)
        print(f"{i:>4} | {str(cell):>18} | {train[cell]:>4} {bar:<20} | {test[cell]:>4}")
    print(f"Train events: {result['train_events']}; holdout events: {result['test_events']}")
    print(f"Top-{args.top_k} holdout event capture: {result['hits']}/{result['test_events']} = {result['capture']:.1%}")
    print(f"Uniform random top-{args.top_k} expected capture: {result['uniform']:.1%}; lift: {result['capture']/result['uniform']:.2f}x")
    print(f"Top cells with >=1 later event: {result['occupied']}/{args.top_k}")
    print("Activity proxy only; not a calibrated hazard or risk estimate, and not earthquake prediction.")


if __name__ == "__main__":
    main()
