"""Streamlit dashboard for the motion-gated vision auditor.

Four views:
  * Feed                 -- the annotated footage, plus a visit log with dwell/idle
  * Gate economics       -- did the gate earn its keep?
  * Invoice reconciliation -- observed visits versus billed trips
  * Live capture         -- start a real camera run from this page

Reads the same SQLite and last_run.json files auditor.py writes. The run record
is what lets the dashboard say LIVE or REPLAY instead of guessing: a live source
is captured once and then replayed from the frames it actually saw, so every
"live" figure here is a recording with a timestamp on it.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from episodes import build_episodes

DB = Path(os.getenv("AUDITOR_DB", "data/auditor.db"))
VIDEO = Path(os.getenv("AUDITOR_VIDEO", "out/annotated.mp4"))
SHEET = Path(os.getenv("AUDITOR_SHEET", "out/contact_sheet.png"))
LAST_RUN = Path(os.getenv("AUDITOR_LAST_RUN", "data/last_run.json"))
REPO = Path(__file__).resolve().parent

# Real public feeds, kept here so the capture tab runs something that exists
# rather than a placeholder. The model is told to count trains and trams too,
# because a rail yard is a logistics yard.
SOURCES = {
    "YouTube live — Amsterdam rail yard (daylight)": {
        "url": "https://www.youtube.com/watch?v=FHJH2yMe6Hw",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
    },
    "Caltrans HLS — Hwy 51 at Exposition Blvd (Sacramento)": {
        "url": "https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8",
        "zone": "data/zone_highway.json",
        "threshold": 8.0,
    },
    "SANRAL snapshot — N2 CCTV 041A (KwaZulu-Natal)": {
        "url": "https://www.i-traffic.co.za/map/Cctv/115--3",
        "zone": "data/zone_highway.json",
        "threshold": 2.5,
    },
    "Local webcam — device index 0": {
        "url": "0",
        "zone": "data/zone_yard.json",
        "threshold": 2.5,
    },
}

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


def load_last_run() -> dict:
    """The run record auditor.py writes. Missing or corrupt means no claim."""
    if not LAST_RUN.exists():
        return {}
    try:
        return json.loads(LAST_RUN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_age(run: dict) -> str:
    ended = run.get("ended")
    if not ended:
        return "at an unknown time"
    try:
        stamp = datetime.fromisoformat(str(ended))
    except ValueError:
        return "at an unknown time"
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    seconds = (datetime.now(timezone.utc) - stamp).total_seconds()
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{int(seconds // 60)} min ago"
    if seconds < 172800:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} days ago"


def show_provenance(run: dict) -> None:
    """Say plainly whether what is on screen was live, when, and from where."""
    mode = str(run.get("mode", "")).lower()
    if mode == "live":
        st.markdown("#### 🔴 LIVE CAPTURE")
        st.markdown(
            f"Captured **{run_age(run)}** from a real live source: "
            f"`{run.get('source', 'unknown source')}`"
        )
        st.caption(
            "This is a recording of the live stream, not a live view. A live "
            "source cannot be re-read, so the frames below are the frames the "
            "auditor actually received. Fetching the stream again now would be "
            "a different scene."
        )
    elif mode == "replay":
        st.markdown("#### 🎞️ REPLAY")
        st.markdown(
            f"Analysed **{run_age(run)}** from recorded footage: "
            f"`{run.get('source', 'unknown file')}`"
        )
        st.caption(
            "Replay mode reads a file, so the video can be re-rendered without "
            "another API call. Nothing here was ever a live feed."
        )
    else:
        st.markdown("#### ⚪ NO RUN RECORD")
        st.caption(
            "`data/last_run.json` is missing, so this dashboard will not claim "
            "the feed was live. Run the auditor, or use Live capture."
        )

    if mode:
        st.caption(
            f"Run `{run.get('run_id', '—')}` · "
            f"Sampled {run.get('sampled', 0)} frames · "
            f"gate passed {run.get('gated', 0)} · "
            f"VLM calls {run.get('calls', 0)} · "
            f"threshold {run.get('gate_threshold', '—')} · "
            f"cadence {run.get('cadence', '—')}s"
        )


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

    run = load_last_run()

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

    # One run at a time. Mixing runs with overlapping video clocks is how a
    # replay truck ends up in the visit log of a live rail yard.
    run_id = str(run.get("run_id") or "")
    if run_id and "run_id" in events.columns:
        scoped = events[events["run_id"] == run_id]
        if not scoped.empty:
            events = scoped

    show_provenance(run)
    st.divider()

    feed, gate, recon, capture = st.tabs(
        ["Feed", "Gate economics", "Invoice reconciliation", "Live capture"]
    )

    with feed:
        video_path = Path(str(run.get("annotated") or VIDEO))
        # Chrome cannot decode the mp4v file OpenCV writes; demo/webify.py puts an
        # H.264 copy beside it and that is the one a browser can play.
        web_copy = video_path.with_name(f"{video_path.stem}_web.mp4")
        if web_copy.exists():
            video_path = web_copy
        left, right = st.columns([2, 3])
        with left:
            if video_path.exists():
                st.video(str(video_path))
                if not web_copy.exists():
                    st.caption(
                        "OpenCV writes `mp4v`, which most browsers refuse. Run "
                        f"`python demo/webify.py {run.get('annotated') or VIDEO}` "
                        "to make an H.264 copy this page will prefer."
                    )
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

        frames = Path(str(run.get("keyframes") or ""))
        stills = sorted(frames.glob("frame_*.png"))[:3] if frames.is_dir() else []
        if stills:
            st.divider()
            st.subheader("Key frames from this run")
            cols = st.columns(len(stills))
            for col, path in zip(cols, stills):
                col.image(str(path), width="stretch")
            st.caption(
                "Annotated stills rendered from the frames this run actually captured. "
                "No still is reused from another run or another camera."
            )
        elif SHEET.exists():
            st.divider()
            st.subheader("Key frames")
            st.image(str(SHEET), width="stretch")

    with gate:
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

        if str(run.get("mode", "")).lower() == "live":
            st.caption(
                "The bundled invoice is truck billing data. If the current run is a "
                "highway or rail feed, any variance below is expected and meaningless: "
                "this tab demonstrates the reconciliation path, it does not claim a "
                "finding about the live scene."
            )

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

    with capture:
        st.subheader("Capture from a real camera")
        st.write(
            "This runs the same `auditor.py` you would run in a terminal, with a hard "
            "duration cap. There is no synthetic fallback: if the stream cannot be "
            "opened, or the key is missing, the run fails and the error appears here."
        )

        preset = st.selectbox("Source", list(SOURCES))
        spec = SOURCES[preset]
        custom = st.text_input(
            "Or paste a stream, snapshot URL or camera index",
            value="",
            placeholder="https://...",
        )
        source = custom.strip() or str(spec["url"])

        c1, c2, c3 = st.columns(3)
        duration = c1.slider("Duration (s)", 15, 120, 30, 5)
        cadence = c2.slider("Cadence (s)", 2, 30, 4, 1)
        threshold = c3.number_input(
            "Gate threshold", min_value=0.5, max_value=30.0,
            value=float(spec["threshold"]), step=0.5,
        )

        zones = ["none"] + [
            p.relative_to(REPO).as_posix()
            for p in sorted((REPO / "data").glob("zone*.json"))
        ]
        default_zone = str(spec["zone"])
        zone = st.selectbox(
            "Zone", zones, index=zones.index(default_zone) if default_zone in zones else 0
        )

        stamp = datetime.now().strftime("%H%M%S")
        frames_dir = f"out/live_frames_{stamp}"
        keyframes_dir = f"out/live_keyframes_{stamp}"
        video_out = f"out/live_{stamp}.mp4"
        max_calls = max(2, int(duration / cadence) + 2)

        command = [
            sys.executable,
            "auditor.py",
            "--source", source,
            "--mode", "live",
            "--duration", str(duration),
            "--gate-fps", "2",
            "--gate-threshold", str(threshold),
            "--cadence", str(cadence),
            "--max-calls", str(max_calls),
            "--save-frames", frames_dir,
            "--frames-dir", keyframes_dir,
            "--annotate", video_out,
        ]
        if zone != "none":
            command += ["--zone", zone]

        def quote(part: str) -> str:
            return f'"{part}"' if " " in part else part

        lines = [quote(command[0]), command[1]]
        i = 2
        while i < len(command):
            if command[i].startswith("--") and i + 1 < len(command):
                lines.append(f"{command[i]} {quote(command[i + 1])}")
                i += 2
            else:
                lines.append(quote(command[i]))
                i += 1
        st.code(" `\n  ".join(lines), language="powershell")
        st.caption(
            "Live runs save every frame they sampled, because a live source cannot be "
            "read twice. The annotated video is rendered from those saved frames, so it "
            "shows what the stream actually delivered — including the gaps."
        )

        if st.button("Run capture", type="primary"):
            with st.status("Capturing from the live source…", expanded=True) as status:
                try:
                    proc = subprocess.run(
                        command,
                        cwd=str(REPO),
                        capture_output=True,
                        text=True,
                        timeout=duration + 300,
                    )
                except subprocess.TimeoutExpired:
                    status.update(label="Capture timed out", state="error")
                    st.error("The capture exceeded its time budget and was stopped.")
                else:
                    output = (proc.stdout or "")[-6000:]
                    if proc.stderr:
                        output += "\n--- stderr ---\n" + proc.stderr[-3000:]
                    st.code(output or "(no output)", language="text")
                    if proc.returncode == 0:
                        status.update(label="Capture finished", state="complete")
                        st.success(
                            "Run finished. The Feed tab will show this capture after a reload."
                        )
                        if st.button("Reload dashboard"):
                            st.rerun()
                    else:
                        status.update(label="Capture failed", state="error")
                        st.error(
                            f"`auditor.py` exited with code {proc.returncode}. "
                            "Nothing was substituted for the missing frames."
                        )


main()
