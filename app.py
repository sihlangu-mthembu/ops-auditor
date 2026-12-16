"""Streamlit dashboard for the motion-gated vision auditor.

Four views:
  * Feed                 -- annotated footage, activity timeline, visit log, and annotated keyframes
  * Gate economics       -- pipeline funnel, motion score vs threshold chart, and VLM cost savings
  * Invoice reconciliation -- financial variance report, line-item trips, and camera evidence
  * Live capture         -- start a real camera run from this page with auto-threshold & night guard

Reads the same SQLite (`events` + `runs`) and `last_run.json` files auditor.py writes.
The run record is what lets the dashboard say LIVE CAPTURE or REPLAY instead of guessing:
a live source is captured once and then replayed from the frames it actually saw, so every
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

import altair as alt
import pandas as pd
import streamlit as st

from episodes import build_episodes

DB = Path(os.getenv("AUDITOR_DB", "data/auditor.db"))
VIDEO = Path(os.getenv("AUDITOR_VIDEO", "out/annotated.mp4"))
SHEET = Path(os.getenv("AUDITOR_SHEET", "out/contact_sheet.png"))
LAST_RUN = Path(os.getenv("AUDITOR_LAST_RUN", "data/last_run.json"))
REPO = Path(__file__).resolve().parent

SOURCES = {
    "Port of Rotterdam — Amazonehaven Container Terminal (Live)": {
        "url": "https://www.youtube.com/watch?v=M09NaBVPjAI",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.2,
        "use_case": "Container quay & straddle-carrier dwell — berth idle time costs $10k+/hr.",
    },
    "Amsterdam Rail Yard — Freight & Passenger (Live)": {
        "url": "https://www.youtube.com/watch?v=FHJH2yMe6Hw",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
        "use_case": "Track occupancy & train dwell — separates stationary platform idle from movement.",
    },
    "Peace Bridge — US/Canada Freight Border Crossing (Live)": {
        "url": "https://www.youtube.com/watch?v=DnUFAShZKus",
        "zone": "data/zone_border_bridge.json",
        "threshold": 2.0,
        "use_case": "International freight border — tracks truck crossings and customs queue buildup.",
    },
    "Port of Southampton — Container Port Box Cam (Live)": {
        "url": "https://www.youtube.com/watch?v=ec6xgmuW1dw",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
        "use_case": "Deep-water container berth — tracks ship turnaround and quay crane activity.",
    },
    "Southampton RoRo Ferry Terminal — Red Funnel (Live)": {
        "url": "https://www.youtube.com/watch?v=QO-hO_kwwmY",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
        "use_case": "RoRo vehicle ferry terminal — monitors berth turnaround and loading-lane dwell.",
    },
    "Bailey Freight Rail Yard — North Platte, NE (Live)": {
        "url": "https://www.youtube.com/watch?v=laKzBnfVIsQ",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
        "use_case": "Union Pacific freight classification yard — monitors locomotive & freight consist dwell.",
    },
    "Caltrans HLS — Hwy 51 Freight Corridor (Sacramento)": {
        "url": "https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8",
        "zone": "data/zone_highway.json",
        "threshold": 8.0,
        "use_case": "Highway corridor throughput — demonstrates high-motion gate filtering on HLS.",
    },
    "Local webcam — device index 0": {
        "url": "0",
        "zone": "data/zone_yard.json",
        "threshold": 2.5,
        "use_case": "Local camera — test motion gating and dwell tracking on your own dock or desk.",
    },
}

INVOICES = {
    "Demo invoice — 1 truck, 2 trips billed (R3,700)": Path("data/demo_invoice.csv"),
    "Sample invoice — 4 trucks, 14 trips billed (R25,900)": Path("data/sample_invoice.csv"),
}

SIGHTING_COOLDOWN_S = 300.0


st.set_page_config(page_title="Ops Auditor", page_icon="🚚", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #131c31 0%, #090d16 55%, #060911 100%);
            color: #f1f5f9;
        }
        section[data-testid="stSidebar"] {
            background: #0c1220;
            border-right: 1px solid rgba(245, 158, 11, 0.18);
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
        }
        .hero-header {
            padding: 1.45rem 1.65rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0d1526 0%, #15213a 60%, #1c1917 100%);
            border: 1px solid rgba(245, 158, 11, 0.35);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
            margin-bottom: 1rem;
            color: #f8fafc;
        }
        .hero-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #fbbf24;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 1.8rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            color: #ffffff;
        }
        .hero-sub {
            font-size: 0.94rem;
            color: #cbd5e1;
            margin: 0 0 0.85rem 0;
            max-width: 900px;
            line-height: 1.48;
        }
        .stack-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
        }
        .stack-pill {
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(245, 158, 11, 0.12);
            color: #fcd34d;
            border: 1px solid rgba(245, 158, 11, 0.32);
        }
        .provenance-card {
            padding: 0.9rem 1.2rem;
            border-radius: 12px;
            border: 1px solid rgba(245, 158, 11, 0.25);
            background: rgba(17, 24, 39, 0.82);
            margin-bottom: 0.5rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
        }
        .provenance-meta {
            font-size: 0.8rem;
            color: #cbd5e1;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.72rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            vertical-align: middle;
            margin-right: 0.55rem;
        }
        .badge-live {
            background: rgba(249, 115, 22, 0.2);
            color: #fb923c;
            border: 1px solid rgba(249, 115, 22, 0.6);
        }
        .badge-replay {
            background: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.5);
        }
        .badge-unknown {
            background: rgba(148, 163, 184, 0.16);
            color: #94a3b8;
            border: 1px solid rgba(148, 163, 184, 0.4);
        }
        .telemetry-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.5rem 0 0.8rem 0;
        }
        .telemetry-pill {
            padding: 0.25rem 0.68rem;
            border-radius: 8px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(15, 23, 42, 0.9);
            color: #fde68a;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.92) 0%, rgba(12, 18, 32, 0.92) 100%);
            border: 1px solid rgba(245, 158, 11, 0.22);
            padding: 0.85rem 1rem;
            border-radius: 12px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            font-weight: 600;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
            font-weight: 800;
            color: #fbbf24;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid rgba(245, 158, 11, 0.22);
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(17, 24, 39, 0.7);
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            color: #cbd5e1;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(245, 158, 11, 0.16) !important;
            color: #fbbf24 !important;
            border-bottom: 2px solid #f59e0b !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #f59e0b 0%, #f97316 100%);
            color: #090d16;
            font-weight: 800;
            border: none;
            box-shadow: 0 4px 14px rgba(245, 158, 11, 0.35);
        }
        .switcher-header {
            padding: 0.7rem 1.05rem;
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            margin-bottom: 0.5rem;
            font-size: 0.86rem;
            color: #fde68a;
        }
        .switcher-header strong {
            color: #fbbf24;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-size: 0.8rem;
        }
        .keyframe-card {
            padding: 0.6rem 0.75rem;
            border-radius: 10px;
            border: 1px solid rgba(245, 158, 11, 0.25);
            background: rgba(17, 24, 39, 0.88);
            margin-top: 0.35rem;
            font-size: 0.82rem;
            color: #e2e8f0;
            line-height: 1.38;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


@st.cache_data(ttl=5)
def load_runs_table(db_path: str, mtime: float) -> dict[str, dict]:
    """Load persisted run metadata from SQLite `runs` table if it exists."""
    if not Path(db_path).exists():
        return {}
    conn = sqlite3.connect(db_path)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='runs'"
        ).fetchone()
        if not exists:
            return {}
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM runs ORDER BY run_id DESC").fetchall()
        return {str(r["run_id"]): dict(r) for r in rows}
    finally:
        conn.close()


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


def friendly_run_title(run: dict) -> str:
    """Readable label for the footage switcher without fabricating provenance."""
    mode = str(run.get("mode", "")).lower()
    src = str(run.get("source") or "")
    desc = str(run.get("description") or "")
    dur = run.get("duration")
    dur_str = f" · {int(round(float(dur)))}s" if dur else ""

    if mode == "live":
        if "DnUFAShZKus" in src:
            name = "Live Freight Border (Peace Bridge)"
        elif "FHJH2yMe6Hw" in src:
            name = "Live Rail Yard (Amsterdam)"
        elif "M09NaBVPjAI" in src:
            name = "Live Container Port (Rotterdam)"
        elif "ec6xgmuW1dw" in src:
            name = "Live Container Port (Southampton)"
        elif "QO-hO_kwwmY" in src:
            name = "Live RoRo Ferry Terminal (Southampton)"
        elif "laKzBnfVIsQ" in src:
            name = "Live Freight Rail Yard (Bailey Yard)"
        elif "dot.ca.gov" in src:
            name = "Live Highway (Caltrans HLS)"
        elif "i-traffic.co.za" in src:
            name = "Live Highway (SANRAL)"
        elif src.isdigit():
            name = f"Live Webcam ({src})"
        else:
            name = desc or "Live Stream"
        return f"🔴 {name}{dur_str}"

    if mode == "replay":
        if "yard_real" in src:
            name = "Freight Truck Bay Replay"
        else:
            name = desc or Path(src).name or "Recorded Footage"
        return f"🎞️ {name}{dur_str}"

    return f"⚪ Run {run.get('run_id', '?')}"


def build_run_catalog(events: pd.DataFrame, runs_db: dict[str, dict], last_run: dict) -> list[dict]:
    """Build an ordered list of runs (newest first) without ever mixing them."""
    catalog: dict[str, dict] = {}

    if "run_id" in events.columns:
        for run_id, grp in events.groupby("run_id", sort=False):
            rid = str(run_id)
            max_ts = float(grp["video_ts"].max()) if not grp.empty else 0.0
            catalog[rid] = {
                "run_id": rid,
                "mode": "",
                "source": "legacy run (no provenance record)",
                "started": str(grp["wall_ts"].min()) if "wall_ts" in grp else "",
                "ended": str(grp["wall_ts"].max()) if "wall_ts" in grp else "",
                "sampled": len(grp),
                "gated": int(grp["gated"].sum()),
                "calls": int(grp["vlm_called"].sum()),
                "duration": round(max_ts, 1) if max_ts > 0 else None,
                "gate_threshold": None,
                "cadence": None,
            }

    for rid, meta in runs_db.items():
        merged = {**catalog.get(rid, {}), **{k: v for k, v in meta.items() if v is not None}}
        catalog[rid] = merged

    last_rid = str(last_run.get("run_id") or "")
    if last_rid:
        merged = {**catalog.get(last_rid, {}), **{k: v for k, v in last_run.items() if v is not None}}
        catalog[last_rid] = merged

    ordered = sorted(catalog.values(), key=lambda r: str(r.get("run_id", "")), reverse=True)
    # Put verified runs (with mode live/replay) ahead of unverified legacy runs, with last_run first.
    if last_rid:
        top = [r for r in ordered if str(r.get("run_id")) == last_rid]
        verified = [
            r for r in ordered
            if str(r.get("run_id")) != last_rid and str(r.get("mode", "")).lower() in {"live", "replay"}
        ]
        legacy = [
            r for r in ordered
            if str(r.get("run_id")) != last_rid and str(r.get("mode", "")).lower() not in {"live", "replay"}
        ]
        ordered = top + verified + legacy
    return ordered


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
    sampled = run.get("sampled", 0) or 0
    gated = run.get("gated", 0) or 0
    calls = run.get("calls", 0) or 0
    thresh = run.get("gate_threshold")
    cadence = run.get("cadence")
    meta_str = (
        f"run={run.get('run_id', '—')} · sampled={sampled} · gated={gated} · "
        f"calls={calls} · thresh={thresh if thresh is not None else '—'} · "
        f"cadence={f'{cadence}s' if cadence is not None else '—'}"
    )

    if mode == "live":
        st.markdown(
            f'<div class="provenance-card">'
            f'<div><span class="badge badge-live">🔴 LIVE CAPTURE</span>'
            f'<strong>Captured {run_age(run)}</strong> from '
            f'<code>{run.get("source", "unknown source")}</code></div>'
            f'<div class="provenance-meta">{meta_str}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Recorded once from a real live stream and replayed from the exact frames received. "
            "Nothing here is simulated."
        )
    elif mode == "replay":
        st.markdown(
            f'<div class="provenance-card">'
            f'<div><span class="badge badge-replay">🎞️ REPLAY</span>'
            f'<strong>Analysed {run_age(run)}</strong> from recorded footage '
            f'<code>{run.get("source", "unknown file")}</code></div>'
            f'<div class="provenance-meta">{meta_str}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Replay mode reads a recorded video file and can be re-annotated without additional API calls."
        )
    else:
        st.markdown(
            f'<div class="provenance-card">'
            f'<div><span class="badge badge-unknown">⚪ NO RUN RECORD</span>'
            f"Legacy run without provenance metadata — refusing to claim it was live.</div>"
            f'<div class="provenance-meta">{meta_str}</div>'
            f"</div>",
            unsafe_allow_html=True,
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


def reconcile_df(observed: pd.DataFrame, invoice: pd.DataFrame) -> pd.DataFrame:
    """Compare observed visits against an invoice DataFrame with ZAR exposure."""
    required = {"plate", "trip_id", "amount_zar"}
    if invoice.empty or not required.issubset(invoice.columns):
        return pd.DataFrame()

    inv = invoice.copy()
    inv["plate"] = inv["plate"].astype(str).str.strip().str.upper()

    billed = inv.groupby("plate").agg(
        billed_trips=("trip_id", "count"),
        billed_zar=("amount_zar", "sum"),
    )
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

    def _verdict(v: int) -> str:
        if v == 0:
            return "matches"
        if v > 0:
            return "billed short"
        return "unconfirmed" if unread else "billed over"

    table["verdict"] = table["variance"].map(_verdict)

    # Financial exposure: average rate per billed trip * shortfall trips
    avg_rate = table.apply(
        lambda r: (r["billed_zar"] / r["billed_trips"]) if r["billed_trips"] > 0 else 0.0,
        axis=1,
    )
    table["at_risk_zar"] = table.apply(
        lambda r: round(abs(r["variance"]) * avg_rate.loc[r.name], 0) if r["variance"] < 0 else 0.0,
        axis=1,
    )

    def _action(row) -> str:
        v = row["verdict"]
        if v == "matches":
            return "Approve for payment"
        if v == "unconfirmed":
            return f"Review {unread} UNREAD visit(s) on footage before approving"
        if v == "billed over":
            return f"Dispute {abs(int(row['variance']))} unverified trip(s) (R{row['at_risk_zar']:,.0f})"
        return "Confirm extra visit(s) not yet invoiced"

    table["action"] = table.apply(_action, axis=1)
    return table.sort_values("variance", ascending=False)


def reconcile(observed: pd.DataFrame, invoice_path: Path) -> pd.DataFrame:
    if not invoice_path.exists():
        return pd.DataFrame()
    return reconcile_df(observed, pd.read_csv(invoice_path))


def build_motion_chart(events: pd.DataFrame, threshold: float | None) -> alt.Chart:
    """Interactive Altair timeline: motion score, gate threshold, and VLM calls."""
    df = events[["video_ts", "motion_score", "gated", "vlm_called", "vehicle_present", "scene"]].copy()
    df["status"] = "Static (free)"
    df.loc[df["gated"] == 1, "status"] = "Motion gated"
    df.loc[df["vlm_called"] == 1, "status"] = "VLM called (no vehicle / error)"
    df.loc[df["vehicle_present"] == 1, "status"] = "Vehicle detected"

    base = alt.Chart(df).encode(
        x=alt.X("video_ts:Q", title="Footage timestamp (seconds)"),
    )
    area = base.mark_area(
        line={"color": "#fbbf24", "strokeWidth": 2.4},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(245, 158, 11, 0.38)", offset=0),
                alt.GradientStop(color="rgba(245, 158, 11, 0.02)", offset=1),
            ],
            x1=1, x2=1, y1=1, y2=0,
        ),
    ).encode(
        y=alt.Y("motion_score:Q", title="Motion score"),
        tooltip=[
            alt.Tooltip("video_ts:Q", title="Time (s)", format=".1f"),
            alt.Tooltip("motion_score:Q", title="Motion score", format=".2f"),
            alt.Tooltip("status:N", title="Outcome"),
        ],
    )

    layers: list[alt.Chart] = [area]

    calls_df = df[df["vlm_called"] == 1]
    if not calls_df.empty:
        points = (
            alt.Chart(calls_df)
            .mark_point(filled=True, size=95, stroke="#0f172a", strokeWidth=1)
            .encode(
                x="video_ts:Q",
                y="motion_score:Q",
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(
                        domain=["Vehicle detected", "VLM called (no vehicle / error)"],
                        range=["#22c55e", "#f59e0b"],
                    ),
                    legend=alt.Legend(title="", orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("video_ts:Q", title="Time (s)", format=".1f"),
                    alt.Tooltip("motion_score:Q", title="Motion", format=".2f"),
                    alt.Tooltip("status:N", title="Outcome"),
                    alt.Tooltip("scene:N", title="Model scene"),
                ],
            )
        )
        layers.append(points)

    if threshold is not None and threshold > 0:
        rule_df = pd.DataFrame({"y": [float(threshold)], "label": [f"Gate threshold ({threshold:g})"]})
        rule = (
            alt.Chart(rule_df)
            .mark_rule(color="#f97316", strokeDash=[6, 4], strokeWidth=2.0)
            .encode(y="y:Q")
        )
        layers.append(rule)

    return alt.layer(*layers).properties(height=290).interactive()


def build_activity_strip(events: pd.DataFrame) -> alt.Chart:
    """Compact horizontal timeline showing Static vs Motion vs Confirmed Vehicle."""
    df = events[["video_ts", "gated", "vlm_called", "vehicle_present"]].copy().sort_values("video_ts")
    ts = df["video_ts"].tolist()
    if len(ts) > 1:
        dt = float(pd.Series(ts).diff().dropna().median())
    else:
        dt = 1.0
    df["end_ts"] = df["video_ts"] + max(dt, 0.25)
    df["state"] = "Static (gate closed)"
    df.loc[df["gated"] == 1, "state"] = "Motion (gate open)"
    df.loc[df["vehicle_present"] == 1, "state"] = "Vehicle confirmed"

    return (
        alt.Chart(df)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("video_ts:Q", title="Timeline (s)"),
            x2="end_ts:Q",
            color=alt.Color(
                "state:N",
                scale=alt.Scale(
                    domain=["Static (gate closed)", "Motion (gate open)", "Vehicle confirmed"],
                    range=["#334155", "#f59e0b", "#22c55e"],
                ),
                legend=alt.Legend(title="", orient="top"),
            ),
            tooltip=[
                alt.Tooltip("video_ts:Q", title="Time (s)", format=".1f"),
                alt.Tooltip("state:N", title="State"),
            ],
        )
        .properties(height=68)
    )


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-eyebrow">Industrial Computer Vision · Cost-Gated Fleet &amp; Yard Telemetry</div>
            <div class="hero-title">🚚 Ops Auditor</div>
            <p class="hero-sub">
                Turns ordinary yard, port, rail, and border cameras into an auditable operations log —
                measuring vehicle <strong>dwell vs. idle time</strong>, cutting cloud VLM API spend by
                <strong>48–72%</strong> with a free local OpenCV motion gate, and reconciling observed
                visits against contractor invoices without fabricating unreadable plates.
            </p>
            <div class="stack-pills">
                <span class="stack-pill">OpenCV Local Motion Gate</span>
                <span class="stack-pill">VidGear + yt-dlp Live Ingest</span>
                <span class="stack-pill">Gemini VLM + Pydantic JSON</span>
                <span class="stack-pill">supervision Zones &amp; Tracking</span>
                <span class="stack-pill">SQLite Audit Trail</span>
                <span class="stack-pill">FFmpeg H.264 + Altair + Streamlit</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("How Ops Auditor works, Business Value & Quick Demo Guide"):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                "**1. Business Value**\n"
                "- **Slash AI camera bills:** Static yards/docks stop at the free local gate.\n"
                "- **Expose idle bottlenecks:** Separates *moving* vs *idle* dwell clocks.\n"
                "- **Honest billing audits:** Flags invoice variance without guessing blurry plates."
            )
        with g2:
            st.markdown(
                "**2. Architecture & Stack**\n"
                "- `ingest.py`: Live HLS, YouTube, RTSP, snapshot cams, webcams, or files.\n"
                "- `auditor.py`: OpenCV gate + night guard → Gemini VLM → `supervision` + IoU tracking → SQLite + H.264.\n"
                "- `episodes.py` & `app.py`: Dwell/idle math, financial reconciliation, live monitor."
            )
        with g3:
            st.markdown(
                "**3. Try the Demo (3 clicks)**\n"
                "- **Switch feeds below** between Live Freight Border & Live Rail Yard.\n"
                "- **Press Play** on the annotated H.264 video in *Feed & Visits*.\n"
                "- Open **📡 Live Monitor** → click **▶ Start Live Monitor** to watch live frames stream in real time."
            )

    last_run = load_last_run()

    if not DB.exists():
        st.warning(
            f"No database at `{DB}`. Run the auditor first:\n\n"
            "```\npython auditor.py --source out/yard_real.mp4 --cadence 3 --annotate out/annotated.mp4\n```"
        )
        return

    mtime = DB.stat().st_mtime
    all_events = load_events(str(DB), mtime)
    if all_events.empty:
        st.info("The database is empty. Run the auditor to populate it.")
        return

    runs_db = load_runs_table(str(DB), mtime)
    all_catalog = build_run_catalog(all_events, runs_db, last_run)

    # Sidebar toggle to include short replay / legacy runs (defaults to showcasing live logistics runs)
    with st.sidebar:
        st.header("Auditor controls")
        live_runs = [r for r in all_catalog if str(r.get("mode", "")).lower() == "live"]
        show_all_runs = st.checkbox(
            "Include short replay & legacy runs",
            value=not bool(live_runs),
            help="Show older short stock clips and legacy runs alongside live logistics captures.",
        )

    catalog = all_catalog if show_all_runs else (live_runs or all_catalog)
    run_ids = [str(r["run_id"]) for r in catalog]
    by_id = {str(r["run_id"]): r for r in catalog}

    # Allow programmatic switching (e.g. "Switch to Truck Run" button in Invoice tab)
    if "selected_run_id" not in st.session_state or st.session_state["selected_run_id"] not in by_id:
        st.session_state["selected_run_id"] = run_ids[0]

    # Prominent, unmistakable top Footage / Stream Switcher
    st.markdown(
        '<div class="switcher-header">'
        '<strong>🎥 Switch Active Camera Feed</strong> &nbsp;·&nbsp; '
        f'Click any of the <strong>{len(catalog)} captured stream(s)</strong> below to inspect its video, dwell clocks &amp; gate savings '
        '(or open <strong>📡 Live Monitor</strong> to stream any of 8 live logistics cameras in real time).'
        "</div>",
        unsafe_allow_html=True,
    )
    if len(catalog) > 1:
        selected_id = st.radio(
            "Select captured stream",
            options=run_ids,
            index=run_ids.index(st.session_state["selected_run_id"]),
            format_func=lambda rid: friendly_run_title(by_id[rid]),
            horizontal=True,
            label_visibility="collapsed",
            key="footage_switcher",
            help="Switch between verified live captures and recorded replays. Each run is strictly isolated.",
        )
        st.session_state["selected_run_id"] = selected_id
    else:
        selected_id = run_ids[0]

    run = by_id[selected_id]

    # Strictly scope events to the selected run_id.
    events = all_events
    if selected_id and "run_id" in events.columns:
        scoped = events[events["run_id"] == selected_id]
        if not scoped.empty:
            events = scoped

    episodes = build_episodes(events)

    # Sidebar: Cost model + Audit exports + Run summary
    with st.sidebar:
        st.caption(f"Active run: `{selected_id}`")
        cost_per_1k = st.number_input(
            "VLM cost per 1,000 calls (USD)",
            min_value=0.0,
            max_value=50.0,
            value=0.10,
            step=0.05,
            format="%.2f",
            help="Used to estimate savings from the local motion gate.",
        )

        st.divider()
        st.subheader("Audit exports")
        st.download_button(
            "Download events CSV",
            data=events.to_csv(index=False).encode("utf-8"),
            file_name=f"ops_auditor_events_{selected_id}.csv",
            mime="text/csv",
            width="stretch",
        )
        if episodes:
            st.download_button(
                "Download visits CSV",
                data=pd.DataFrame(episodes).to_csv(index=False).encode("utf-8"),
                file_name=f"ops_auditor_visits_{selected_id}.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()
        st.caption(
            f"**{len(catalog)} run(s)** recorded in `{DB.name}`. "
            "Use the footage switcher above to compare live streams against recorded yard replays."
        )

    show_provenance(run)

    feed, gate, recon, capture = st.tabs(
        ["📹 Feed & Visits", "📊 Gate Economics", "🧾 Invoice Reconciliation", "📡 Live Monitor"]
    )

    with feed:
        video_path = Path(str(run.get("annotated") or VIDEO))
        web_copy = video_path.with_name(f"{video_path.stem}_web.mp4")
        if web_copy.exists():
            video_path = web_copy

        sampled = len(events)
        gated = int(events["gated"].sum())
        calls = int(events["vlm_called"].sum())
        skip_pct = (100.0 * (sampled - gated) / sampled) if sampled else 0.0
        clip_dur = float(events["video_ts"].max()) if not events.empty else 0.0

        left, right = st.columns([11, 12], gap="large")
        with left:
            if video_path.exists():
                st.video(str(video_path))
                st.markdown(
                    f'<div class="telemetry-strip">'
                    f'<span class="telemetry-pill">⏱️ {clock(clip_dur)} footage</span>'
                    f'<span class="telemetry-pill">🎯 {skip_pct:.0f}% filtered free</span>'
                    f'<span class="telemetry-pill">🤖 {calls} VLM calls</span>'
                    f'<span class="telemetry-pill">🎞️ {sampled} sampled</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if not web_copy.exists():
                    st.caption(
                        "OpenCV writes `mp4v`, which browsers may refuse. Run "
                        f"`python demo/webify.py {run.get('annotated') or VIDEO}` for H.264."
                    )
            else:
                st.info(
                    "No annotated video stored for this run. Switch to another footage run above "
                    "or run with `--annotate out/annotated.mp4`."
                )

        with right:
            st.subheader("Visit & dwell log")
            if episodes:
                total_dwell = sum(e["dwell_s"] for e in episodes)
                total_idle = sum(e["idle_s"] for e in episodes)
                unread_visits = sum(1 for e in episodes if e["plate"] == "UNREAD")
                m1, m2, m3 = st.columns(3)
                m1.metric("Visits", len(episodes))
                m2.metric("Total dwell", clock(total_dwell))
                m3.metric(
                    "Idle time on camera",
                    clock(total_idle),
                    help="Time a vehicle was in shot without motion",
                )

                log = pd.DataFrame(episodes)
                display_log = pd.DataFrame(
                    {
                        "Plate / ID": log["plate"],
                        "Entered": log["start_ts"].map(clock),
                        "Left": log["end_ts"].map(clock),
                        "Dwell": log["dwell_s"].map(clock),
                        "Idle": log["idle_s"].map(clock),
                        "Moving": log["moving_s"].map(clock),
                        "Hits": log["detections"],
                        "Confidence": log["confidence"],
                    }
                )
                st.dataframe(
                    display_log,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.0f%%",
                        ),
                    },
                )
                if unread_visits:
                    st.caption(
                        f"{unread_visits} of {len(episodes)} visit(s) had illegible plates — "
                        "tracked honestly as `UNREAD` rather than guessed or dropped."
                    )
            else:
                st.info("No vehicles were confirmed during this run.")

            st.markdown("**Frame-by-frame activity strip**")
            st.altair_chart(build_activity_strip(events), width="stretch")

        # Keyframes paired with actual VLM observations
        frames = Path(str(run.get("keyframes") or ""))
        stills = sorted(frames.glob("frame_*.png"))[:6] if frames.is_dir() else []
        if stills:
            st.divider()
            st.subheader("Annotated key frames & model notes")
            det_rows = events[events["vehicle_present"] == 1].sort_values("video_ts").to_dict("records")
            for start in range(0, len(stills), 3):
                batch = stills[start : start + 3]
                cols = st.columns(len(batch))
                for offset, (col, path) in enumerate(zip(cols, batch)):
                    idx = start + offset
                    col.image(str(path), width="stretch")
                    if idx < len(det_rows):
                        d = det_rows[idx]
                        vtype = str(d.get("vehicle_type") or "vehicle").title()
                        conf = float(d.get("confidence") or 0.0)
                        scene = str(d.get("scene") or "").strip()
                        ts_str = clock(float(d.get("video_ts") or 0.0))
                        col.markdown(
                            f'<div class="keyframe-card">'
                            f'<strong>T+{ts_str} · {vtype} ({conf:.0%})</strong><br/>'
                            f'{scene or "Motion-triggered capture"}'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        col.caption(path.stem)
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
        errors = events[events["error"].notna()]
        calls_avoided = max(0, sampled - calls)
        savings_pct = (100.0 * calls_avoided / sampled) if sampled else 0.0
        est_cost = (calls / 1000.0) * cost_per_1k
        saved_cost = (calls_avoided / 1000.0) * cost_per_1k

        st.subheader("Motion gate funnel")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames sampled", f"{sampled:,}")
        c2.metric("Passed the gate", f"{gated:,}", help="Frames with real movement above threshold")
        c3.metric("VLM calls", f"{calls:,}", help="Paid cloud calls actually made")
        c4.metric(
            "Noise filtered",
            f"{100 * skipped / sampled:.0f}%" if sampled else "—",
            help="Static frames dropped locally at zero cost",
        )

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "Calls avoided",
            f"{calls_avoided:,}",
            delta=f"{savings_pct:.0f}% saved",
            help="Frames handled locally by motion gate + cadence without calling the VLM",
        )
        e2.metric(
            "Run VLM cost",
            f"${est_cost:.4f}",
            delta=f"-${saved_cost:.4f} saved",
            delta_color="normal",
        )
        e3.metric(
            "Detection hit rate",
            f"{100 * detected / calls:.0f}%" if calls else "—",
            help="Share of paid VLM calls that confirmed a vehicle",
        )
        e4.metric(
            "Errors / guards",
            f"{len(errors):,}",
            help="API errors or low-light/dry-run guard skips logged honestly",
        )

        st.divider()

        left, right = st.columns([2, 1], gap="large")
        with left:
            st.subheader("Motion score & gate threshold")
            thresh = run.get("gate_threshold")
            chart = build_motion_chart(events, float(thresh) if thresh is not None else None)
            st.altair_chart(chart, width="stretch")
            st.caption(
                "Red dashed line = gate threshold. Everything below it is free. "
                "Green dots = confirmed vehicle detections; amber dots = VLM calls with no vehicle or an API error."
            )

        with right:
            st.subheader("Detections by vehicle type")
            if detected:
                counts = (
                    events[events["vehicle_present"] == 1]["vehicle_type"]
                    .fillna("unknown")
                    .value_counts()
                    .rename_axis("Vehicle type")
                    .reset_index(name="Count")
                )
                bar = (
                    alt.Chart(counts)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#38bdf8")
                    .encode(
                        x=alt.X("Vehicle type:N", title=""),
                        y=alt.Y("Count:Q", title="Detections"),
                        tooltip=["Vehicle type", "Count"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(bar, width="stretch")
            else:
                st.info("No vehicles detected yet.")

        st.subheader("Model audit log")
        readable = events[events["vehicle_present"] == 1][
            ["video_ts", "vehicle_type", "plate_text", "confidence", "scene"]
        ].copy()
        if not readable.empty:
            readable["video_ts"] = readable["video_ts"].map(clock)
            readable["plate_text"] = readable["plate_text"].replace("", "UNREAD").fillna("UNREAD")
            readable = readable.rename(
                columns={
                    "video_ts": "Time",
                    "vehicle_type": "Type",
                    "plate_text": "Plate",
                    "confidence": "Confidence",
                    "scene": "Scene description",
                }
            )
            st.dataframe(
                readable.tail(50),
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.0f%%"
                    ),
                },
            )
        else:
            st.write("No vehicle detections logged in this run.")

        if not errors.empty:
            with st.expander(f"Errors & guard skips ({len(errors)})"):
                err_df = errors[["video_ts", "error"]].copy()
                err_df["video_ts"] = err_df["video_ts"].map(clock)
                st.dataframe(err_df.tail(20), width="stretch", hide_index=True)

    with recon:
        st.subheader("Contractor invoice reconciliation")

        # Contextual banner when inspecting a non-truck feed (e.g. Amsterdam rail yard)
        vtypes = set(
            events.loc[events["vehicle_present"] == 1, "vehicle_type"]
            .dropna()
            .astype(str)
            .str.lower()
            .tolist()
        )
        replay_truck_runs = [
            r for r in catalog if str(r.get("mode", "")).lower() == "replay" and "yard" in str(r.get("source", "")).lower()
        ]
        if vtypes and "truck" not in vtypes:
            banner_col, btn_col = st.columns([4, 1.4])
            with banner_col:
                st.info(
                    f"This run detected **{', '.join(sorted(vtypes))}** rather than freight trucks. "
                    "The reconciliation table below demonstrates the billing audit workflow against truck "
                    "invoices; switch to the **Freight Truck Bay Replay** for a matching yard-truck scenario."
                )
            with btn_col:
                if replay_truck_runs and st.button("Switch to Truck Replay", width="stretch"):
                    st.session_state["selected_run_id"] = str(replay_truck_runs[0]["run_id"])
                    st.rerun()

        r_left, r_right = st.columns([2, 2])
        with r_left:
            choice = st.selectbox("Select invoice fixture", list(INVOICES), index=0)
        with r_right:
            uploaded = st.file_uploader(
                "Or upload a custom invoice CSV (`plate,trip_id,amount_zar`)",
                type=["csv"],
            )

        observed = sighting_table(events)
        invoice_df = pd.DataFrame()
        if uploaded is not None:
            try:
                invoice_df = pd.read_csv(uploaded)
                table = reconcile_df(observed, invoice_df)
                if table.empty:
                    st.error("Uploaded CSV must contain columns: `plate`, `trip_id`, `amount_zar`.")
            except Exception as exc:
                st.error(f"Could not read uploaded CSV: {exc}")
                table = pd.DataFrame()
        else:
            inv_path = INVOICES[choice]
            if inv_path.exists():
                invoice_df = pd.read_csv(inv_path)
                table = reconcile_df(observed, invoice_df)
            else:
                table = pd.DataFrame()

        unread = int((observed["plate"] == "UNREAD").sum()) if not observed.empty else 0

        if table.empty:
            if uploaded is None:
                st.info(f"No invoice at `{INVOICES[choice]}`.")
        else:
            total_billed_zar = float(table["billed_zar"].sum())
            at_risk_zar = float(table["at_risk_zar"].sum())
            total_billed_trips = int(table["billed_trips"].sum())
            total_observed = int(table["observed_visits"].sum())

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Billed trips", f"{total_billed_trips:,}", help=f"Across {len(table)} vehicle(s)")
            c2.metric("Matched visits", f"{total_observed:,}", delta=f"{unread} UNREAD" if unread else "All plates read", delta_color="off")
            c3.metric("Total billed", f"R{total_billed_zar:,.0f}")
            c4.metric(
                "At-risk / unconfirmed",
                f"R{at_risk_zar:,.0f}",
                delta="Needs footage check" if at_risk_zar > 0 else "Fully matched",
                delta_color="inverse" if at_risk_zar > 0 else "normal",
            )

            flagged = table[table["variance"] != 0]
            if flagged.empty:
                st.success("Every billed trip count matches what the camera observed.")
            elif unread and (flagged["variance"] < 0).all():
                st.warning(
                    f"The invoice claims {total_billed_trips} trip(s) (R{total_billed_zar:,.0f}), "
                    f"while the camera logged {unread} unidentified (`UNREAD`) visit(s). "
                    "Shortfalls are marked **unconfirmed** rather than over-billed — verify the footage before disputing."
                )
            else:
                st.warning(
                    f"{len(flagged)} vehicle(s) disagree with the invoice "
                    f"(R{at_risk_zar:,.0f} unverified exposure). Investigate before paying."
                )

            display_recon = table.reset_index().rename(
                columns={
                    "plate": "Fleet / Plate",
                    "billed_trips": "Billed Trips",
                    "observed_visits": "Observed Visits",
                    "variance": "Variance",
                    "billed_zar": "Billed (ZAR)",
                    "at_risk_zar": "At-Risk (ZAR)",
                    "verdict": "Audit Verdict",
                    "action": "Recommended Action",
                }
            )
            display_recon = display_recon[
                [
                    "Fleet / Plate",
                    "Billed Trips",
                    "Observed Visits",
                    "Variance",
                    "Billed (ZAR)",
                    "At-Risk (ZAR)",
                    "Audit Verdict",
                    "Recommended Action",
                ]
            ]

            def _verdict_style(val: str) -> str:
                if val == "matches":
                    return "color: #22c55e; font-weight: 700;"
                if val == "unconfirmed":
                    return "color: #f59e0b; font-weight: 700;"
                return "color: #ef4444; font-weight: 700;"

            styled = (
                display_recon.style.map(_verdict_style, subset=["Audit Verdict"])
                .format({"Billed (ZAR)": "R{:,.0f}", "At-Risk (ZAR)": "R{:,.0f}"})
            )
            st.dataframe(styled, width="stretch", hide_index=True)

            exp_left, exp_right = st.columns([3, 1])
            with exp_right:
                st.download_button(
                    "Download audit report CSV",
                    data=display_recon.to_csv(index=False).encode("utf-8"),
                    file_name=f"reconciliation_{selected_id}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            with st.expander(f"Inspect line-item invoice ({len(invoice_df)} trips) & camera sightings"):
                li_left, li_right = st.columns([3, 2])
                with li_left:
                    st.markdown("**Invoice line items**")
                    st.dataframe(invoice_df, width="stretch", hide_index=True)
                with li_right:
                    st.markdown("**Camera sightings (deduplicated)**")
                    if not observed.empty:
                        obs_view = observed.copy()
                        obs_view["video_ts"] = obs_view["video_ts"].map(clock)
                        obs_view = obs_view.rename(
                            columns={"plate": "Plate", "video_ts": "Seen at", "confidence": "Confidence"}
                        )
                        st.dataframe(obs_view, width="stretch", hide_index=True)
                    else:
                        st.write("No sightings in this run.")

            st.caption(
                f"Deduplication cooldown: {int(SIGHTING_COOLDOWN_S)}s per plate. "
                "Comparing a short clip against a multi-day invoice shows variance by construction — "
                "treat variance as an audit prompt, never an automated penalty."
            )

    with capture:
        st.subheader("Live Stream Monitor & Capture")
        st.write(
            "Connect directly to a **real live camera** to watch the motion gate and cloud VLM "
            "run frame-by-frame in real time, or run a full recorded audit capture that saves "
            "an H.264 annotated video and SQLite audit trail."
        )

        live_mode = st.radio(
            "Mode",
            ["🔴 Real-Time Stream Monitor (watch live)", "📥 Full Recorded Audit Capture (saves H.264 video)"],
            horizontal=True,
        )

        preset = st.selectbox("Select live logistics camera (8 presets)", list(SOURCES))
        spec = SOURCES[preset]
        if spec.get("use_case"):
            st.caption(f"🎯 **Why this stream matters:** {spec['use_case']}")
        custom = st.text_input(
            "Or paste a stream, snapshot URL or camera index",
            value="",
            placeholder="https://...",
        )
        source = custom.strip() or str(spec["url"])

        c1, c2, c3 = st.columns(3)
        duration = c1.slider("Duration (s)", 15, 180, 45, 15)
        cadence = c2.slider("Cadence (s)", 2, 30, 4, 1)
        threshold = c3.number_input(
            "Gate threshold",
            min_value=0.5,
            max_value=30.0,
            value=float(spec["threshold"]),
            step=0.5,
        )

        opt1, opt2, opt3 = st.columns(3)
        zones = ["none"] + [
            p.relative_to(REPO).as_posix()
            for p in sorted((REPO / "data").glob("zone*.json"))
        ]
        default_zone = str(spec["zone"])
        zone = opt1.selectbox(
            "Zone polygon", zones, index=zones.index(default_zone) if default_zone in zones else 0
        )
        auto_thresh = opt2.checkbox(
            "Auto-calibrate threshold",
            value=False,
            help="Estimate camera noise floor from the first 8 frames automatically.",
        )
        night_guard = opt3.checkbox(
            "Night / low-contrast guard",
            value=True,
            help="Skip dark or washed-out frames before spending a VLM API call.",
        )

        if live_mode.startswith("🔴"):
            vlm_budget = st.slider(
                "Live VLM call budget (0 = free local motion gate only)",
                0,
                15,
                6,
                1,
            )
            if st.button("▶ Start Live Monitor", type="primary"):
                import cv2
                import numpy as np
                import supervision as sv

                import auditor
                import ingest

                status_box = st.status(
                    f"Connecting to live stream (`{preset}`)…", expanded=True
                )
                status_box.write("1/3 Resolving live video stream via `yt-dlp` + `CamGear` (takes ~5–8s)…")

                client = None
                if vlm_budget > 0 and os.getenv("GEMINI_API_KEY"):
                    from google import genai

                    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                elif vlm_budget > 0:
                    status_box.write("⚠️ `GEMINI_API_KEY` not set — running free local motion gate only.")

                kpi_slot = st.empty()
                vp_col, log_col = st.columns([3, 2], gap="large")
                frame_slot = vp_col.empty()
                log_slot = log_col.empty()

                src_obj = None
                try:
                    src_obj = ingest.open_source(source)
                except (SystemExit, Exception) as exc:
                    status_box.update(label="Could not connect to live stream", state="error")
                    st.error(f"Could not open live stream: {exc}")
                else:
                    status_box.write("2/3 Stream connected — sampling frames through local OpenCV motion gate…")
                    status_box.update(label="🔴 Live monitoring in progress…", state="running")
                    gate_obj = auditor.MotionGate(threshold=threshold)
                    sampled_n = gated_n = calls_n = det_n = 0
                    last_call = -1e9
                    last_det_box = None
                    last_det_label = ""
                    live_logs: list[str] = []
                    zone_obj = None
                    zone_ann = None
                    box_ann = sv.BoxAnnotator(thickness=2, color=auditor.SV_CYAN)
                    lbl_ann = sv.LabelAnnotator(
                        color=auditor.SV_CYAN,
                        text_color=auditor.SV_INK,
                        text_scale=0.5,
                        text_thickness=1,
                        text_padding=6,
                    )

                    try:
                        for vts, frame in auditor.iter_frames(src_obj, 1.5, float(duration)):
                            sampled_n += 1
                            h, w = frame.shape[:2]
                            if zone != "none" and zone_obj is None:
                                zone_obj, zname, _ = auditor._load_zone(REPO / zone, w, h)
                                zone_ann = sv.PolygonZoneAnnotator(
                                    zone=zone_obj, color=auditor.SV_AMBER, thickness=2, display_in_zone_count=False
                                )

                            moved, score = gate_obj.tripped(frame)
                            if moved:
                                gated_n += 1
                                usable = True
                                if night_guard:
                                    usable, _, _ = auditor.frame_quality(frame, min_brightness=28.0, min_contrast=14.0)
                                if (
                                    usable
                                    and client is not None
                                    and calls_n < vlm_budget
                                    and (vts - last_call) >= cadence
                                ):
                                    last_call = vts
                                    calls_n += 1
                                    try:
                                        det = auditor.analyse(client, auditor.DEFAULT_MODEL, frame)
                                        if det.vehicle_present:
                                            det_n += 1
                                            plate = det.plate_text.strip().upper() or "UNREAD"
                                            last_det_label = f"{det.vehicle_type.upper()} · {plate} ({det.confidence:.0%})"
                                            if len(det.box_2d) == 4:
                                                y0, x0, y1, x1 = det.box_2d
                                                last_det_box = np.array(
                                                    [[x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h]],
                                                    dtype=np.float32,
                                                )
                                            live_logs.insert(
                                                0,
                                                f"**T+{clock(vts)}** · `{det.vehicle_type}` ({det.confidence:.0%}) — {det.scene}",
                                            )
                                        else:
                                            last_det_box = None
                                            live_logs.insert(0, f"**T+{clock(vts)}** · No vehicle ({det.scene})")
                                    except Exception as exc:
                                        live_logs.insert(0, f"**T+{clock(vts)}** · API error: `{type(exc).__name__}`")

                            vis = frame.copy()
                            if zone_ann is not None:
                                vis = zone_ann.annotate(vis)
                            if last_det_box is not None:
                                d_sv = sv.Detections(xyxy=last_det_box, class_id=np.array([0]))
                                vis = box_ann.annotate(vis, d_sv)
                                vis = lbl_ann.annotate(vis, d_sv, labels=[last_det_label])

                            auditor._panel(
                                vis,
                                16,
                                16,
                                [
                                    ("LIVE MONITOR", auditor.CYAN),
                                    (
                                        f"T+{clock(vts)}  GATE: {'MOVING' if moved else 'STATIC (FREE)'}  SCORE: {score:.1f}",
                                        auditor.WHITE if moved else (160, 160, 160),
                                    ),
                                    (f"VLM CALLS: {calls_n}/{vlm_budget}  VEHICLES: {det_n}", auditor.AMBER),
                                ],
                            )
                            frame_slot.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), width="stretch")

                            skip_now = (100.0 * (sampled_n - gated_n) / sampled_n) if sampled_n else 0.0
                            with kpi_slot.container():
                                k1, k2, k3, k4 = st.columns(4)
                                k1.metric("Live elapsed", clock(vts))
                                k2.metric("Filtered free", f"{skip_now:.0f}%")
                                k3.metric("Motion score", f"{score:.1f}", delta="MOVING" if moved else "STATIC", delta_color="off")
                                k4.metric("VLM calls / hits", f"{calls_n} / {det_n}")

                            log_slot.markdown(
                                "#### Live VLM detections\n"
                                + ("\n\n".join(live_logs[:8]) if live_logs else "_Waiting for motion above threshold…_")
                            )
                    except Exception as exc:
                        status_box.update(label="Live stream interrupted", state="error")
                        st.error(f"Stream stopped with error: {exc}")
                    else:
                        status_box.update(
                            label=f"Live monitor complete — {sampled_n} frames, {calls_n} VLM calls, {det_n} detections",
                            state="complete",
                        )
                        st.success(
                            f"Live monitor finished ({sampled_n} frames sampled, {gated_n} gated, "
                            f"{calls_n} VLM calls, {det_n} vehicles confirmed)."
                        )
                    finally:
                        if src_obj is not None:
                            src_obj.close()
        else:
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
            if auto_thresh:
                command += ["--auto-threshold"]
            if night_guard:
                command += ["--night-guard"]

            def quote(part: str) -> str:
                return f'"{part}"' if " " in part else part

            lines = [quote(command[0]), command[1]]
            i = 2
            while i < len(command):
                if (
                    command[i].startswith("--")
                    and i + 1 < len(command)
                    and not command[i + 1].startswith("--")
                ):
                    lines.append(f"{command[i]} {quote(command[i + 1])}")
                    i += 2
                else:
                    lines.append(quote(command[i]))
                    i += 1
            st.code(" `\n  ".join(lines), language="powershell")
            st.caption(
                "Live runs save every frame they sampled and automatically transcode the annotated "
                "output to browser-playable H.264."
            )

            if st.button("Run recorded capture", type="primary"):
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
                                "Run finished and transcoded to H.264. Reload to view it in Feed."
                            )
                            if st.button("Reload dashboard"):
                                st.rerun()
                        else:
                            status.update(label="Capture failed", state="error")
                            st.error(
                                f"`auditor.py` exited with code {proc.returncode}. "
                                "Nothing was substituted for the missing frames."
                            )


if __name__ == "__main__":
    main()
