"""Streamlit view of the committed experiment outputs.

    streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from seismic import catalog as cat
from seismic.metrics import topk_hits

ROOT = Path(__file__).resolve().parent


@st.cache_data
def load():
    result = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(ROOT / "results" / "test_predictions.csv.gz")
    events = pd.read_csv(ROOT / "data" / "derived" / "events_m30.csv.gz")
    events["month"] = events["time"].str[:7]
    return result, predictions, events


def cell_polygons(frame, column, k):
    """One map record per cell; the k highest-scoring cells get a dark outline."""
    ranked = frame.sort_values(column, ascending=False, kind="stable").reset_index(drop=True)
    peak = max(float(ranked[column].max()), 1e-9)
    records = []
    for rank, row in enumerate(ranked.itertuples(index=False), 1):
        south = cat.LAT_RANGE[0] + row.row * cat.STEP
        west = cat.LON_RANGE[0] + row.col * cat.STEP
        p = float(getattr(row, column))
        strength = np.sqrt(p / peak)
        records.append(dict(
            rank=rank, south=south, west=west, probability=round(p, 4), observed=int(row.observed),
            polygon=[[west, south], [west + cat.STEP, south],
                     [west + cat.STEP, south + cat.STEP], [west, south + cat.STEP]],
            fill=[220, int(200 * (1 - strength)), 30, int(20 + 180 * strength)],
            line=[20, 20, 20, 255] if rank <= k else [120, 120, 120, 40],
            width=2500 if rank <= k else 300))
    return records


def main():
    st.set_page_config(page_title="Seismic activity ranking", layout="wide")
    st.title("Historical seismic activity ranking")
    st.warning("Experimental hazard proxy built from past catalog activity. "
               "This is NOT earthquake prediction and NOT a warning system. "
               "For hazard information use the USGS and your state geological survey.")
    result, predictions, events = load()
    methods = [c for c in predictions.columns if c not in ("month", "row", "col", "observed")]
    left, middle, right = st.columns(3)
    month = left.selectbox("Test month", sorted(predictions["month"].unique(), reverse=True))
    method = middle.selectbox("Method", methods, format_func=lambda n: n.replace("_", " "))
    k = right.slider("Cells flagged (top k)", 5, 60, 22)

    frame = predictions[predictions["month"] == month]
    records = cell_polygons(frame, method, k)
    month_events = events[events["month"] == month]
    positives = int(frame["observed"].sum())
    hits = topk_hits(frame["observed"].to_numpy(), frame[method].to_numpy(), k)
    a, b, c = st.columns(3)
    a.metric("Cells with an observed M≥3 event", positives)
    b.metric(f"Captured in top {k}", f"{hits:.1f}")
    c.metric("Expected from random choice", f"{positives * k / len(frame):.1f}")

    layers = [
        pdk.Layer("PolygonLayer", records, get_polygon="polygon", get_fill_color="fill",
                  get_line_color="line", get_line_width="width", pickable=True),
        pdk.Layer("ScatterplotLayer", month_events, get_position=["longitude", "latitude"],
                  get_radius="mag * mag * 700", get_fill_color=[30, 60, 200, 190]),
    ]
    st.pydeck_chart(pdk.Deck(
        layers=layers, map_style=None,
        initial_view_state=pdk.ViewState(latitude=37.0, longitude=-119.5, zoom=4.7),
        tooltip={"text": "rank {rank}\nprobability {probability}\nobserved {observed}"}))
    st.caption("Red shade: forecast probability of at least one M≥3 event in the cell that month. "
               "Dark outline: top k cells. Blue dots: M≥3 events that were later observed.")

    st.subheader(f"Top {k} cells for {month}")
    st.dataframe(pd.DataFrame(records[:k])[["rank", "south", "west", "probability", "observed"]],
                 hide_index=True)
    st.subheader("Test-period metrics (all months)")
    st.dataframe(pd.DataFrame([{"method": name, "kind": info["kind"], **info["test"]}
                               for name, info in result["methods"].items()]), hide_index=True)
    diff = result["comparison"]["test_log_loss_model_minus_baseline"]
    st.write(f"Best model ({result['comparison']['best_model']}) minus best baseline "
             f"({result['comparison']['best_baseline']}) test log loss: {diff['mean']:+.5f} "
             f"(95% month bootstrap {diff['ci95_low']:+.5f} to {diff['ci95_high']:+.5f}; "
             "negative favours the model).")


main()
