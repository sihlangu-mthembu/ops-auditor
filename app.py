"""Streamlit dashboard for the motion-gated vision auditor.

Three views:
  * Feed                 -- the annotated footage, plus a visit log with dwell/idle
  * Gate economics       -- did the gate earn its keep?
  * Invoice reconciliation -- observed visits versus billed trips

Reads the same SQLite file auditor.py writes.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from episodes import build_episodes

DB = Path(os.getenv("AUDITOR_DB", "data/auditor.db"))
VIDEO = Path(os.getenv("AUDITOR_VIDEO", "out/annotated.mp4"))
SHEET = Path(os.getenv("AUDITOR_SHEET", "out/contact_sheet.png"))

INVOICES = {
    "Demo invoice (one visit, two trips billed)": Path("data/demo_invoice.csv"),
    "Sample invoice (5 days, 14 trips)": Path("data/sample_invoice.csv"),
}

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


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def sighting_table(events: pd.DataFrame, cooldown_s: float = SIGHTING_COOLDOWN_S) -> pd.DataFrame:
    """Collapse detections into distinct visits per plate.

    A visit whose plate could not be read is kept and labelled UNREAD. Dropping
    it would quietly turn "we could not identify this truck" into "no truck
    came", which is the one conclusion the camera does not support.
    """
    cols = ["plate", "video_ts", "confidence"]
    if events.empty:
        return pd.DataFrame(columns=cols)

    hits = events[events["vehicle_present"] == 1].sort_values("video_ts")

    rows, last_seen = [], {}
    for row in hits.itertuples():
        raw = row.plate_text
        plate = str(raw).strip().upper() if pd.notna(raw) else ""
        plate = plate or "UNREAD"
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
    # An UNREAD visit cannot be matched to a line item, so it cannot be counted
    # against any particular truck. It still changes what a shortfall means.
    known = observed[observed["plate"] != "UNREAD"] if not observed.empty else observed
    seen = (
        known.groupby("plate").size().rename("observed_visits")
        if not known.empty
        else pd.Series(dtype=int, name="observed_visits")
    )

    table = billed.join(seen, how="outer").fillna(
        {"billed_trips": 0, "billed_zar": 0, "observed_visits": 0}
    )
    table["billed_trips"] = table["billed_trips"].astype(int)
    table["observed_visits"] = table["observed_visits"].astype(int)
    table["variance"] = table["observed_visits"] - table["billed_trips"]
    unread = int((observed["plate"] == "UNREAD").sum()) if not observed.empty else 0
    table["verdict"] = table["variance"].map(
        lambda v: "matches"
        if v == 0
        else ("billed short" if v > 0 else ("unconfirmed" if unread else "billed over"))
    )
    return table.sort_values("variance", ascending=False)


def main() -> None:
    st.title("Ops auditor")
    st.caption(
        "Motion gate → cloud VLM → SQLite. The gate is the product: it decides "
        "which frames are worth paying a model to look at."
    )

    if not DB.exists():
        st.warning(
            f"No database at `{DB}`. Run the auditor first:\n\n"
            "```\npython demo/make_clip.py out/demo_yard.mp4\n"
            "python auditor.py --source out/demo_yard.mp4 --cadence 3 --annotate out/annotated.mp4\n```"
        )
        return

    events = load_events(str(DB), DB.stat().st_mtime)
    if events.empty:
        st.info("The database is empty. Run the auditor to populate it.")
        return

    feed, live, recon = st.tabs(["Feed", "Gate economics", "Invoice reconciliation"])

    with feed:
        left, right = st.columns([2, 3])
        with left:
            if VIDEO.exists():
                st.video(str(VIDEO))
                st.caption(
                    "Boxes are refreshed only when the gate fires. Between detections "
                    "the last box is held while the visit stays open, so a parked truck "
                    "keeps its box without costing another API call."
                )
            else:
                st.info("No annotated video yet. Run with `--annotate out/annotated.mp4`.")

        with right:
            st.subheader("Visit log")
            episodes = build_episodes(events)
            if episodes:
                log = pd.DataFrame(episodes).rename(
                    columns={
                        "plate": "plate",
                        "start_ts": "entered",
                        "end_ts": "left",
                        "dwell_s": "dwell",
                        "idle_s": "idle",
                        "moving_s": "moving",
                        "detections": "detections",
                        "confidence": "confidence",
                    }
                )
                log["entered"] = log["entered"].map(clock)
                log["left"] = log["left"].map(clock)
                log["dwell"] = log["dwell"].map(clock)
                log["idle"] = log["idle"].map(clock)
                log["moving"] = log["moving"].map(clock)
                st.dataframe(
                    log[["plate", "entered", "dwell", "idle", "moving"]],
                    width="stretch",
                    hide_index=True,
                )
                total_idle = sum(e["idle_s"] for e in episodes)
                st.metric(
                    "Idle time on camera",
                    f"{clock(total_idle)}",
                    help="Time a vehicle was in shot but not moving",
                )
            else:
                st.write("No visits recorded yet.")

        if SHEET.exists():
            st.divider()
            st.subheader("Key frames")
            st.image(str(SHEET), width="stretch")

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
            st.caption(
                "Everything under the line is free. The spikes are the only moments "
                "that justified a model call."
            )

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
        st.dataframe(readable.tail(50), width="stretch", hide_index=True)

        errors = events[events["error"].notna()]
        if not errors.empty:
            with st.expander(f"Errors ({len(errors)})"):
                st.dataframe(errors[["video_ts", "error"]].tail(20), hide_index=True)

    with recon:
        st.subheader("Billed trips vs. observed visits")

        choice = st.selectbox("Invoice", list(INVOICES), index=0)
        observed = sighting_table(events)
        table = reconcile(observed, INVOICES[choice])

        unread = int((observed["plate"] == "UNREAD").sum()) if not observed.empty else 0
        if unread:
            st.info(
                f"{unread} visit(s) could not be identified because the plate was "
                "unreadable. They still count towards dwell and idle time, and they are "
                "why a shortfall below is marked *unconfirmed* rather than *over-billed*: "
                "the camera saw a truck, it just could not read its number."
            )

        if table.empty:
            st.info(f"No invoice at `{INVOICES[choice]}`.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Trucks billed", len(table))
            c2.metric("Trips billed", int(table["billed_trips"].sum()))
            c3.metric("Billed value", f"R{table['billed_zar'].sum():,.0f}")
            c4.metric("Unidentified visits", unread, help="Trucks seen but not matched to a plate")

            st.dataframe(table, width="stretch")

            flagged = table[table["variance"] != 0]
            if flagged.empty:
                st.success("Every truck's billed trip count matches what the camera saw.")
            elif unread and (flagged["variance"] < 0).all():
                st.warning(
                    "The invoice claims more trips than the camera could identify. "
                    "Unreadable plates are the likely cause here, so this is a prompt to "
                    "check the footage — not proof of over-billing."
                )
            else:
                st.warning(
                    f"{len(flagged)} truck(s) disagree with the invoice. "
                    "Investigate before paying."
                )

            st.caption(
                "Observed visits are deduplicated detection episodes: two readings of the "
                f"same plate within {int(SIGHTING_COOLDOWN_S)}s count as one visit. This is a "
                "proxy for gate crossings, not a line-crossing counter. Treat variance as a "
                "question to investigate, not a verdict. Comparing a nine-second clip against a "
                "billing period will show variance by construction."
            )


main()
