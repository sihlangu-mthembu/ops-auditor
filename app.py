"""Streamlit dashboard for the motion-gated vision auditor.

Two views:
  * Live audit          -- did the gate earn its keep, and what did the VLM see?
  * Invoice reconciliation -- observed sightings versus billed trips.

Reads the same SQLite file auditor.py writes.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB = Path(os.getenv("AUDITOR_DB", "data/auditor.db"))
INVOICE = Path(os.getenv("AUDITOR_INVOICE", "data/sample_invoice.csv"))

# A truck seen twice inside this window is one visit, not two. Without it the
# count tracks frames-with-a-truck, which is meaningless against a trip count.
SIGHTING_COOLDOWN_S = 300.0


st.set_page_config(page_title="Ops Auditor", page_icon="🚚", layout="wide")


@st.cache_data(ttl=5)
def load_events(db_path: str, mtime: float) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM events ORDER BY video_ts", conn)
    finally:
        conn.close()
    return df


def sighting_table(events: pd.DataFrame, cooldown_s: float = SIGHTING_COOLDOWN_S) -> pd.DataFrame:
    """Collapse detections into distinct visits per plate."""
    cols = ["plate", "video_ts", "confidence"]
    if events.empty:
        return pd.DataFrame(columns=cols)

    hits = events[
        (events["vehicle_present"] == 1) & (events["plate_text"].fillna("").str.strip() != "")
    ].sort_values("video_ts")

    rows, last_seen = [], {}
    for row in hits.itertuples():
        plate = str(row.plate_text).strip().upper()
        previous = last_seen.get(plate)
        if previous is None or row.video_ts - previous >= cooldown_s:
            rows.append({"plate": plate, "video_ts": row.video_ts, "confidence": row.confidence})
        last_seen[plate] = row.video_ts

    return pd.DataFrame(rows, columns=cols)


def reconcile(observed: pd.DataFrame, invoice_path: Path) -> pd.DataFrame:
    if not invoice_path.exists():
        return pd.DataFrame()

    invoice = pd.read_csv(invoice_path)
    invoice["plate"] = invoice["plate"].str.strip().str.upper()

    billed = invoice.groupby("plate").agg(
        billed_trips=("trip_id", "count"),
        billed_zar=("amount_zar", "sum"),
    )
    seen = observed.groupby("plate").size().rename("observed_visits") if not observed.empty else pd.Series(dtype=int, name="observed_visits")

    table = billed.join(seen, how="outer").fillna({"billed_trips": 0, "billed_zar": 0, "observed_visits": 0})
    table["billed_trips"] = table["billed_trips"].astype(int)
    table["observed_visits"] = table["observed_visits"].astype(int)
    table["variance"] = table["observed_visits"] - table["billed_trips"]
    table["verdict"] = table["variance"].map(
        lambda v: "matches" if v == 0 else ("billed short" if v > 0 else "billed over")
    )
    return table.sort_values("variance", ascending=False)


def main() -> None:
    st.title("Ops auditor")
    st.caption(
        "Motion gate → cloud VLM → SQLite. The gate is the product: it decides "
        "which frames are worth paying a model to look at."
    )

    if not DB.exists():
        st.warning(f"No database at `{DB}`. Run the auditor first:\n\n"
                   "```\npython auditor.py --source clip.mp4 --dry-run\n```")
        return

    events = load_events(str(DB), DB.stat().st_mtime)
    if events.empty:
        st.info("The database is empty. Run the auditor to populate it.")
        return

    live, recon = st.tabs(["Live audit", "Invoice reconciliation"])

    with live:
        sampled = len(events)
        gated = int(events["gated"].sum())
        calls = int(events["vlm_called"].sum())
        skipped = sampled - gated
        detected = int((events["vehicle_present"] == 1).sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames sampled", f"{sampled:,}")
        c2.metric("Passed the gate", f"{gated:,}", help="Frames with real movement")
        c3.metric("VLM calls", f"{calls:,}", help="Paid calls actually made")
        c4.metric(
            "Noise filtered",
            f"{100 * skipped / sampled:.0f}%" if sampled else "—",
            help="Static frames never sent to the API",
        )

        st.divider()

        left, right = st.columns([2, 1])
        with left:
            st.subheader("Motion score over time")
            chart = events.set_index("video_ts")["motion_score"].rename("motion")
            st.line_chart(chart, height=260)

        with right:
            st.subheader("Detections")
            if detected:
                counts = (
                    events[events["vehicle_present"] == 1]["vehicle_type"]
                    .fillna("unknown")
                    .value_counts()
                )
                st.bar_chart(counts, height=260)
            else:
                st.write("No vehicles detected yet.")

        st.subheader("What the model actually saw")
        readable = events[events["vehicle_present"] == 1][
            ["video_ts", "vehicle_type", "plate_text", "confidence", "scene"]
        ]
        st.dataframe(readable.tail(50), use_container_width=True, hide_index=True)

        errors = events[events["error"].notna()]
        if not errors.empty:
            with st.expander(f"Errors ({len(errors)})"):
                st.dataframe(errors[["video_ts", "error"]].tail(20), hide_index=True)

    with recon:
        st.subheader("Billed trips vs. observed visits")

        observed = sighting_table(events)
        table = reconcile(observed, INVOICE)

        if table.empty:
            st.info(f"No invoice at `{INVOICE}`.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Trucks billed", len(table))
            c2.metric("Trips billed", int(table["billed_trips"].sum()))
            c3.metric("Billed value", f"R{table['billed_zar'].sum():,.0f}")

            st.dataframe(table, use_container_width=True)

            flagged = table[table["variance"] != 0]
            if flagged.empty:
                st.success("Every truck's billed trip count matches what the camera saw.")
            else:
                st.warning(
                    f"{len(flagged)} truck(s) disagree with the invoice. "
                    "Investigate before paying."
                )

            st.caption(
                "Observed visits are deduplicated detection episodes: two readings of the "
                f"same plate within {int(SIGHTING_COOLDOWN_S)}s count as one visit. This is a "
                "proxy for gate crossings, not a substitute for a line-crossing counter. "
                "Treat variance as a question to investigate, not a verdict."
            )


main()
