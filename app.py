"""Streamlit dashboard for the motion-gated vision auditor.

Three views:
  * Feed & visits   -- annotated footage, visit dwell/idle log, activity strip, gate events
  * Gate economics  -- funnel, motion score vs threshold, projected monthly call savings
  * Live monitor    -- real-time stream monitor and recorded H.264 audit capture

Reads the SQLite (`events` + `runs`) and `last_run.json` files auditor.py writes.
The run record is what lets the dashboard say LIVE CAPTURE or REPLAY instead of
guessing: a live source is captured once and replayed from the frames it actually
saw, so every "live" figure here is a recording with a timestamp on it.
"""

from __future__ import annotations

import html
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
LAST_RUN = Path(os.getenv("AUDITOR_LAST_RUN", "data/last_run.json"))
REPO = Path(__file__).resolve().parent
REPO_URL = "https://github.com/sihlangu-mthembu/ops-auditor"

# Palette (mirrors .streamlit/config.toml and the video overlays in auditor.py)
AMBER = "#f59e0b"
AMBER_LIGHT = "#fbbf24"
ORANGE = "#f97316"
GREEN = "#22c55e"
RED = "#ef4444"
SLATE = "#94a3b8"
INK = "#090d16"

# Known public cameras: (kind, place, why it matters). Used for labels only;
# provenance always comes from the run record, never from this table.
SITES = {
    "DnUFAShZKus": (
        "Freight Border",
        "Peace Bridge · Buffalo NY / Fort Erie ON",
        "Truck crossings and customs-queue dwell on an international freight corridor.",
    ),
    "FHJH2yMe6Hw": (
        "Rail Yard",
        "Amsterdam · Netherlands",
        "Track occupancy and train dwell: stationary platform time versus movement.",
    ),
    "M09NaBVPjAI": (
        "Container Port",
        "Amazonehaven · Port of Rotterdam",
        "Quay activity and berth idle time at Europe's largest container port.",
    ),
    "ec6xgmuW1dw": (
        "Container Port",
        "Port of Southampton · UK",
        "Deep-water container berth: ship turnaround and quay crane activity.",
    ),
    "QO-hO_kwwmY": (
        "RoRo Ferry Terminal",
        "Red Funnel · Southampton UK",
        "Vehicle ferry berth: turnaround time and loading-lane dwell.",
    ),
    "laKzBnfVIsQ": (
        "Freight Rail Yard",
        "Bailey Yard · North Platte NE",
        "Union Pacific classification yard: locomotive and consist dwell.",
    ),
}

SOURCES = {
    "Freight Border — Peace Bridge, US/Canada": {
        "url": "https://www.youtube.com/watch?v=DnUFAShZKus",
        "zone": "data/zone_border_bridge.json",
        "threshold": 2.0,
    },
    "Rail Yard — Amsterdam": {
        "url": "https://www.youtube.com/watch?v=FHJH2yMe6Hw",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
    },
    "Container Port — Rotterdam Amazonehaven": {
        "url": "https://www.youtube.com/watch?v=M09NaBVPjAI",
        "zone": "data/zone_port_quay.json",
        "threshold": 1.2,
    },
    "Container Port — Southampton": {
        "url": "https://www.youtube.com/watch?v=ec6xgmuW1dw",
        "zone": "data/zone_port_quay.json",
        "threshold": 1.5,
    },
    "RoRo Ferry Terminal — Southampton Red Funnel": {
        "url": "https://www.youtube.com/watch?v=QO-hO_kwwmY",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
    },
    "Freight Rail Yard — Bailey Yard, Nebraska": {
        "url": "https://www.youtube.com/watch?v=laKzBnfVIsQ",
        "zone": "data/zone_yard_live.json",
        "threshold": 1.5,
    },
    "Highway Corridor — Caltrans Hwy 51 (HLS)": {
        "url": "https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8",
        "zone": "data/zone_highway.json",
        "threshold": 8.0,
    },
    "Local webcam — device 0": {
        "url": "0",
        "zone": "data/zone_yard.json",
        "threshold": 2.5,
    },
}

SIGHTING_COOLDOWN_S = 300.0


st.set_page_config(page_title="Ops Auditor", page_icon="◆", layout="wide")


# --------------------------------------------------------------------------- #
# styling
# --------------------------------------------------------------------------- #


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
            font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
        }
        code, .mono { font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace !important; }

        /* hide default Streamlit chrome for a product feel */
        #MainMenu, footer, .stDeployButton, [data-testid="stToolbar"],
        [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
        header[data-testid="stHeader"] { background: transparent; height: 0; }

        .stApp {
            background:
                radial-gradient(1200px 500px at 85% -10%, rgba(245,158,11,0.08), transparent 60%),
                radial-gradient(900px 400px at -10% 10%, rgba(30,58,138,0.18), transparent 60%),
                #090d16;
        }
        .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
        section[data-testid="stSidebar"] {
            background: #0b111d;
            border-right: 1px solid rgba(148,163,184,0.10);
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

        /* brand bar */
        .brand { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom: 1.1rem; }
        .brand-left { display:flex; align-items:center; gap:0.85rem; }
        .logo {
            width: 42px; height: 42px; border-radius: 11px;
            background: linear-gradient(135deg, #fbbf24 0%, #f97316 100%);
            display:flex; align-items:center; justify-content:center;
            color: #090d16; font-weight: 800; font-size: 0.95rem; letter-spacing: -0.02em;
            box-shadow: 0 6px 20px rgba(245,158,11,0.28);
        }
        .brand-name { font-size: 1.35rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; line-height: 1.1; }
        .brand-tag { font-size: 0.82rem; color: #94a3b8; margin-top: 2px; }
        .brand-chip {
            font-size: 0.74rem; font-weight: 600; color: #cbd5e1;
            padding: 0.32rem 0.7rem; border-radius: 999px;
            border: 1px solid rgba(148,163,184,0.18); background: rgba(15,23,42,0.6);
        }
        .dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#f97316;
               margin-right:6px; box-shadow:0 0 0 3px rgba(249,115,22,0.18); vertical-align: 1px; }

        /* stat tiles */
        .tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 0.7rem; margin: 0.2rem 0 0.4rem 0; }
        .tile {
            background: linear-gradient(180deg, rgba(17,24,39,0.85), rgba(11,17,29,0.85));
            border: 1px solid rgba(148,163,184,0.12);
            border-radius: 12px; padding: 0.85rem 1rem;
        }
        .tile-label { font-size: 0.7rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; }
        .tile-value { font-size: 1.6rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; margin-top: 0.2rem; line-height: 1.15; }
        .tile-value.accent { color: #fbbf24; }
        .tile-sub { font-size: 0.76rem; color: #64748b; margin-top: 0.15rem; }

        /* section labels */
        .eyebrow {
            font-size: 0.7rem; font-weight: 700; color: #f59e0b;
            text-transform: uppercase; letter-spacing: 0.12em; margin: 1.3rem 0 0.55rem 0;
        }
        .eyebrow.first { margin-top: 0.2rem; }

        /* feed switcher: radio rendered as selectable cards */
        .st-key-feedswitch div[role="radiogroup"] { gap: 0.6rem; flex-wrap: wrap; }
        .st-key-feedswitch div[role="radiogroup"] > label {
            background: rgba(15,23,42,0.75);
            border: 1px solid rgba(148,163,184,0.16);
            border-radius: 10px; padding: 0.6rem 1rem; margin: 0;
            transition: border-color .15s ease, background .15s ease;
        }
        .st-key-feedswitch div[role="radiogroup"] > label:hover { border-color: rgba(245,158,11,0.45); }
        .st-key-feedswitch div[role="radiogroup"] > label > div:first-child { display: none; }
        .st-key-feedswitch div[role="radiogroup"] > label:has(input:checked) {
            background: rgba(245,158,11,0.10);
            border-color: #f59e0b;
            box-shadow: 0 0 0 1px rgba(245,158,11,0.35) inset;
        }
        .st-key-feedswitch div[role="radiogroup"] > label p { font-size: 0.86rem; font-weight: 600; color: #e2e8f0; }

        /* run header */
        .run-card {
            display:flex; flex-wrap:wrap; justify-content:space-between; gap: 1rem 2rem;
            padding: 1.05rem 1.25rem; border-radius: 14px; margin: 0.9rem 0 0.3rem 0;
            background: linear-gradient(135deg, rgba(17,24,39,0.92), rgba(15,23,42,0.75));
            border: 1px solid rgba(148,163,184,0.14);
        }
        .run-title { font-size: 1.2rem; font-weight: 700; color: #f8fafc; margin: 0.35rem 0 0.15rem 0; letter-spacing: -0.01em; }
        .run-place { font-size: 0.85rem; color: #94a3b8; }
        .run-why { font-size: 0.85rem; color: #cbd5e1; margin-top: 0.35rem; max-width: 560px; }
        .run-meta { display:grid; grid-template-columns: repeat(4, auto); gap: 0.35rem 1.6rem; align-content:center; }
        .run-meta .k { font-size: 0.68rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
        .run-meta .v { font-size: 0.92rem; color: #e2e8f0; font-weight: 600; }
        .run-meta a { color: #fbbf24; text-decoration: none; }
        .badge { display:inline-block; padding: 0.18rem 0.6rem; border-radius: 999px; font-size: 0.68rem;
                 font-weight: 800; letter-spacing: 0.08em; }
        .badge-live { background: rgba(249,115,22,0.14); color: #fb923c; border: 1px solid rgba(249,115,22,0.5); }
        .badge-replay { background: rgba(148,163,184,0.12); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35); }
        .prov-note { font-size: 0.76rem; color: #64748b; margin: 0.25rem 0 0.4rem 0.2rem; }

        /* chips under video */
        .chips { display:flex; flex-wrap:wrap; gap: 0.45rem; margin: 0.55rem 0 0.2rem 0; }
        .chip { font-size: 0.75rem; font-weight: 600; color: #cbd5e1; padding: 0.22rem 0.6rem;
                border-radius: 7px; background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.14); }
        .chip b { color: #fbbf24; font-weight: 700; }

        /* dwell split bar */
        .split { height: 10px; border-radius: 999px; overflow: hidden; display:flex; background: #1e293b; margin: 0.5rem 0 0.35rem 0; }
        .split .mv { background: #22c55e; }
        .split .id { background: linear-gradient(90deg, #f59e0b, #f97316); }
        .split-legend { display:flex; gap: 1rem; font-size: 0.75rem; color: #94a3b8; margin-bottom: 0.6rem; }
        .sw { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:5px; vertical-align: 0; }

        /* empty + info cards */
        .note {
            padding: 0.95rem 1.1rem; border-radius: 12px; font-size: 0.86rem; line-height: 1.5; color: #cbd5e1;
            background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.14); border-left: 3px solid #f59e0b;
        }
        .note strong { color: #f8fafc; }
        .note .quote { color: #fbbf24; font-style: italic; }

        /* gate event cards */
        .ev { margin-top: 0.45rem; font-size: 0.8rem; color: #cbd5e1; line-height: 1.4; }
        .ev-head { display:flex; align-items:center; gap: 0.45rem; margin-bottom: 0.2rem; }
        .ev-t { font-family: 'JetBrains Mono', monospace; color: #94a3b8; font-size: 0.75rem; }
        .tag { font-size: 0.66rem; font-weight: 800; letter-spacing: 0.06em; padding: 0.12rem 0.45rem; border-radius: 5px; white-space: nowrap; }
        .tag-hit { background: rgba(34,197,94,0.14); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }
        .tag-none { background: rgba(148,163,184,0.12); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.3); }
        .tag-err { background: rgba(239,68,68,0.12); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
        .tag-skip { background: rgba(245,158,11,0.10); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }

        /* funnel */
        .funnel-row { display:grid; grid-template-columns: 150px 1fr 60px; align-items:center; gap: 0.8rem; margin: 0.42rem 0; }
        .funnel-label { font-size: 0.8rem; color: #cbd5e1; font-weight: 600; }
        .funnel-track { height: 22px; background: rgba(30,41,59,0.6); border-radius: 6px; overflow: hidden; }
        .funnel-bar { height: 100%; border-radius: 6px; }
        .funnel-val { font-size: 0.85rem; color: #f8fafc; font-weight: 700; text-align:right; font-family: 'JetBrains Mono', monospace; }

        /* tabs */
        .stTabs [data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid rgba(148,163,184,0.14); }
        .stTabs [data-baseweb="tab"] { padding: 0.55rem 1.05rem; color: #94a3b8; font-weight: 600; background: transparent; }
        .stTabs [aria-selected="true"] { color: #fbbf24 !important; }
        .stTabs [data-baseweb="tab-highlight"] { background-color: #f59e0b !important; }

        /* buttons */
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(90deg, #f59e0b, #f97316); color: #090d16; font-weight: 700; border: 0;
            box-shadow: 0 6px 18px rgba(245,158,11,0.25);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.7); color: #e2e8f0;
        }
        div[data-testid="stExpander"] details { border: 1px solid rgba(148,163,184,0.14); border-radius: 12px; background: rgba(15,23,42,0.5); }
        div[data-testid="stVideo"] video, div[data-testid="stImage"] img { border-radius: 10px; }
        div[data-testid="stMetric"] {
            background: rgba(17,24,39,0.85); border: 1px solid rgba(148,163,184,0.12); border-radius: 12px; padding: 0.7rem 0.9rem;
        }
        div[data-testid="stMetricValue"] { color: #fbbf24; font-weight: 800; }

        /* sidebar */
        .side-title { font-size: 0.7rem; font-weight: 700; color: #f59e0b; text-transform: uppercase; letter-spacing: 0.12em; margin: 0.4rem 0 0.4rem 0; }
        .side-foot { font-size: 0.76rem; color: #64748b; line-height: 1.5; }
        .side-foot a { color: #fbbf24; text-decoration: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def styled(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Apply the dashboard's dark chart theme to any Altair chart."""
    return (
        chart.configure(background="transparent", font="Inter")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=SLATE,
            titleColor="#64748b",
            titleFontWeight=500,
            titleFontSize=11,
            labelFontSize=11,
            gridColor="rgba(148,163,184,0.10)",
            domainColor="rgba(148,163,184,0.22)",
            tickColor="rgba(148,163,184,0.22)",
        )
        .configure_legend(labelColor="#cbd5e1", titleColor=SLATE, labelFontSize=11, symbolType="circle")
    )


def tiles(items: list[tuple[str, str, str, bool]]) -> None:
    """Render a row of stat tiles: (label, value, sub, accent)."""
    cells = "".join(
        f'<div class="tile"><div class="tile-label">{html.escape(lbl)}</div>'
        f'<div class="tile-value{" accent" if accent else ""}">{html.escape(val)}</div>'
        f'<div class="tile-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub, accent in items
    )
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


def eyebrow(text: str, first: bool = False) -> None:
    st.markdown(f'<div class="eyebrow{" first" if first else ""}">{html.escape(text)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=5)
def load_events(db_path: str, mtime: float) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query("SELECT * FROM events ORDER BY video_ts", conn)
    finally:
        conn.close()


@st.cache_data(ttl=5)
def load_runs_table(db_path: str, mtime: float) -> dict[str, dict]:
    """Persisted run metadata from the SQLite `runs` table, if present."""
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


def load_last_run() -> dict:
    """The run record auditor.py writes. Missing or corrupt means no claim."""
    if not LAST_RUN.exists():
        return {}
    try:
        return json.loads(LAST_RUN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def site_for(run: dict) -> tuple[str, str, str]:
    """(kind, place, why) for a run, derived from its source."""
    src = str(run.get("source") or "")
    for vid, info in SITES.items():
        if vid in src:
            return info
    if "dot.ca.gov" in src:
        return ("Highway Corridor", "Caltrans Hwy 51 · Sacramento CA", "High-motion HLS feed: stress-tests the gate.")
    if "i-traffic.co.za" in src:
        return ("Highway Corridor", "SANRAL i-TRAFFIC · South Africa", "Snapshot camera polled on an interval.")
    if "yard_real" in src:
        return ("Loading Bay", "Stock footage · Mixkit", "Short recorded clip of a truck arriving at a warehouse bay.")
    if src.isdigit():
        return ("Local Camera", f"Device {src}", "Local webcam capture.")
    return ("Camera", Path(src).name or src or "Unknown source", "")


def run_label(run: dict, detections: int) -> str:
    kind, place, _ = site_for(run)
    short = place.split(" · ")[0]
    dur = run.get("duration")
    dur_s = f" · {int(round(float(dur)))}s" if dur else ""
    hits = f" · {detections} hit{'s' if detections != 1 else ''}"
    tag = "" if str(run.get("mode", "")).lower() == "live" else "  (replay)"
    return f"{kind} — {short}{dur_s}{hits}{tag}"


def build_run_catalog(events: pd.DataFrame, runs_db: dict[str, dict], last_run: dict) -> list[dict]:
    """All runs, merged from events, the runs table and last_run.json. Never mixed."""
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
        catalog[rid] = {**catalog.get(rid, {}), **{k: v for k, v in meta.items() if v is not None}}
    last_rid = str(last_run.get("run_id") or "")
    if last_rid:
        catalog[last_rid] = {**catalog.get(last_rid, {}), **{k: v for k, v in last_run.items() if v is not None}}
    return sorted(catalog.values(), key=lambda r: str(r.get("run_id", "")), reverse=True)


def run_age(run: dict) -> str:
    ended = run.get("ended")
    if not ended:
        return "unknown"
    try:
        stamp = datetime.fromisoformat(str(ended))
    except ValueError:
        return "unknown"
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


# --------------------------------------------------------------------------- #
# legacy reconciliation helpers (kept for the test-suite and CLI users)
# --------------------------------------------------------------------------- #


def sighting_table(events: pd.DataFrame, cooldown_s: float = SIGHTING_COOLDOWN_S) -> pd.DataFrame:
    """Collapse detections into distinct visits per plate; unreadable plates stay UNREAD."""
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
    """Compare observed visits with an invoice. UNREAD visits make shortfalls 'unconfirmed'."""
    required = {"plate", "trip_id", "amount_zar"}
    if invoice.empty or not required.issubset(invoice.columns):
        return pd.DataFrame()
    inv = invoice.copy()
    inv["plate"] = inv["plate"].astype(str).str.strip().str.upper()
    billed = inv.groupby("plate").agg(billed_trips=("trip_id", "count"), billed_zar=("amount_zar", "sum"))
    known = observed[observed["plate"] != "UNREAD"] if not observed.empty else observed
    seen = (
        known.groupby("plate").size().rename("observed_visits")
        if not known.empty
        else pd.Series(dtype=int, name="observed_visits")
    )
    table = billed.join(seen, how="outer").fillna({"billed_trips": 0, "billed_zar": 0, "observed_visits": 0})
    table["billed_trips"] = table["billed_trips"].astype(int)
    table["observed_visits"] = table["observed_visits"].astype(int)
    table["variance"] = table["observed_visits"] - table["billed_trips"]
    unread = int((observed["plate"] == "UNREAD").sum()) if not observed.empty else 0
    table["verdict"] = table["variance"].map(
        lambda v: "matches" if v == 0 else ("billed short" if v > 0 else ("unconfirmed" if unread else "billed over"))
    )
    return table.sort_values("variance", ascending=False)


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #


def outcome_of(row) -> str:
    if row.get("vlm_called") == 1:
        if isinstance(row.get("error"), str) and row["error"] and row["error"] != "dry-run":
            return "API error (logged)"
        if row.get("vehicle_present") == 1:
            return "Vehicle confirmed"
        return "No vehicle"
    if row.get("gated") == 1:
        return "Motion, no call"
    return "Static (free)"


def build_motion_chart(events: pd.DataFrame, threshold: float | None) -> alt.Chart:
    df = events[["video_ts", "motion_score", "gated", "vlm_called", "vehicle_present", "scene", "error"]].copy()
    df["status"] = [outcome_of(r) for r in df.to_dict("records")]
    df["scene"] = df["scene"].fillna("")

    base = alt.Chart(df).encode(x=alt.X("video_ts:Q", title="Seconds into capture"))
    area = base.mark_area(
        interpolate="monotone",
        line={"color": AMBER_LIGHT, "strokeWidth": 2},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(245,158,11,0.02)", offset=0),
                alt.GradientStop(color="rgba(245,158,11,0.32)", offset=1),
            ],
            x1=1, x2=1, y1=1, y2=0,
        ),
    ).encode(
        y=alt.Y("motion_score:Q", title="Motion score"),
        tooltip=[
            alt.Tooltip("video_ts:Q", title="t (s)", format=".1f"),
            alt.Tooltip("motion_score:Q", title="Motion", format=".2f"),
            alt.Tooltip("status:N", title="Outcome"),
        ],
    )
    layers: list[alt.Chart] = [area]

    calls = df[df["vlm_called"] == 1]
    if not calls.empty:
        layers.append(
            alt.Chart(calls)
            .mark_point(filled=True, size=110, stroke=INK, strokeWidth=1.5, opacity=1)
            .encode(
                x="video_ts:Q",
                y="motion_score:Q",
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(
                        domain=["Vehicle confirmed", "No vehicle", "API error (logged)"],
                        range=[GREEN, SLATE, RED],
                    ),
                    legend=alt.Legend(title=None, orient="top-left", direction="horizontal"),
                ),
                tooltip=[
                    alt.Tooltip("video_ts:Q", title="t (s)", format=".1f"),
                    alt.Tooltip("status:N", title="Outcome"),
                    alt.Tooltip("scene:N", title="Model said"),
                ],
            )
        )
    if threshold:
        layers.append(
            alt.Chart(pd.DataFrame({"y": [float(threshold)]}))
            .mark_rule(color=ORANGE, strokeDash=[5, 4], strokeWidth=1.6)
            .encode(y="y:Q")
        )
        layers.append(
            alt.Chart(pd.DataFrame({"y": [float(threshold)], "t": [f"gate threshold {threshold:g}"]}))
            .mark_text(align="left", dx=6, dy=-7, color=ORANGE, fontSize=10, fontWeight=600)
            .encode(y="y:Q", x=alt.value(0), text="t:N")
            .transform_calculate(dummy="0")
        )
    return alt.layer(*layers).properties(height=300)


def build_activity_strip(events: pd.DataFrame) -> alt.Chart:
    df = events[["video_ts", "gated", "vlm_called", "vehicle_present"]].copy().sort_values("video_ts")
    dt = float(df["video_ts"].diff().dropna().median()) if len(df) > 1 else 1.0
    df["end_ts"] = df["video_ts"] + max(dt, 0.25)
    df["state"] = "Static (gate closed)"
    df.loc[df["gated"] == 1, "state"] = "Motion (gate open)"
    df.loc[df["vehicle_present"] == 1, "state"] = "Vehicle confirmed"
    return (
        alt.Chart(df)
        .mark_rect(cornerRadius=3)
        .encode(
            x=alt.X("video_ts:Q", title=None),
            x2="end_ts:Q",
            color=alt.Color(
                "state:N",
                scale=alt.Scale(
                    domain=["Static (gate closed)", "Motion (gate open)", "Vehicle confirmed"],
                    range=["#1e293b", AMBER, GREEN],
                ),
                legend=alt.Legend(title=None, orient="top-left", direction="horizontal"),
            ),
            tooltip=[alt.Tooltip("video_ts:Q", title="t (s)", format=".1f"), alt.Tooltip("state:N", title="State")],
        )
        .properties(height=54)
    )


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #


def render_brand(n_live: int) -> None:
    st.markdown(
        f"""
        <div class="brand">
          <div class="brand-left">
            <div class="logo">OA</div>
            <div>
              <div class="brand-name">Ops Auditor</div>
              <div class="brand-tag">Cost-gated computer vision for ports, rail yards &amp; freight borders</div>
            </div>
          </div>
          <div class="brand-chip"><span class="dot"></span>{n_live} live capture{'s' if n_live != 1 else ''} · SQLite audit trail</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about() -> None:
    with st.expander("What this does and how it works"):
        a, b, c = st.columns(3, gap="large")
        a.markdown(
            "**Why it matters**\n\n"
            "Most yard and port footage is nothing happening. A local OpenCV gate drops static frames "
            "for free, so the paid vision model only sees real movement. Presence and motion are tracked "
            "separately, which is what turns footage into **dwell vs. idle** time."
        )
        b.markdown(
            "**Pipeline**\n\n"
            "Live stream (yt-dlp + VidGear) → motion gate + night guard (OpenCV) → Gemini VLM with a "
            "Pydantic schema → supervision zones & tracking → SQLite audit trail → H.264 video."
        )
        c.markdown(
            "**Try it**\n\n"
            "Pick a feed below and press play. *Gate economics* shows what the gate saved. "
            "*Live monitor* connects to a camera now; it takes about 6 seconds to resolve the stream."
        )


def render_run_header(run: dict) -> None:
    mode = str(run.get("mode", "")).lower()
    kind, place, why = site_for(run)
    src = str(run.get("source") or "")
    if src.startswith("http"):
        src_html = f'<a href="{html.escape(src)}" target="_blank">open source ↗</a>'
    else:
        src_html = html.escape(Path(src).name or src)
    badge = (
        '<span class="badge badge-live">● LIVE CAPTURE</span>'
        if mode == "live"
        else '<span class="badge badge-replay">REPLAY</span>'
        if mode == "replay"
        else '<span class="badge badge-replay">NO RUN RECORD</span>'
    )
    dur = run.get("duration")
    thresh = run.get("gate_threshold")
    cad = run.get("cadence")
    st.markdown(
        f"""
        <div class="run-card">
          <div>
            {badge}
            <div class="run-title">{html.escape(kind)}</div>
            <div class="run-place">{html.escape(place)}</div>
            <div class="run-why">{html.escape(why)}</div>
          </div>
          <div class="run-meta">
            <div><div class="k">Captured</div><div class="v">{run_age(run)}</div></div>
            <div><div class="k">Length</div><div class="v">{f"{int(round(float(dur)))}s" if dur else "—"}</div></div>
            <div><div class="k">Gate threshold</div><div class="v">{thresh if thresh is not None else "—"}</div></div>
            <div><div class="k">Cadence</div><div class="v">{f"{cad:g}s" if cad is not None else "—"}</div></div>
            <div><div class="k">Run ID</div><div class="v mono" style="font-size:0.8rem">{html.escape(str(run.get("run_id", "—")))}</div></div>
            <div><div class="k">Source</div><div class="v">{src_html}</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    note = {
        "live": "Recorded from a real live stream and replayed from the exact frames received. Nothing is simulated.",
        "replay": "Analysed from a recorded file. Replays can be re-rendered without further API calls.",
    }.get(mode, "This run has no provenance record, so the dashboard makes no claim that it was live.")
    st.markdown(f'<div class="prov-note">{note}</div>', unsafe_allow_html=True)


def render_feed(run: dict, events: pd.DataFrame, episodes: list[dict]) -> None:
    video_path = Path(str(run.get("annotated") or VIDEO))
    web_copy = video_path.with_name(f"{video_path.stem}_web.mp4")
    if web_copy.exists():
        video_path = web_copy

    sampled = len(events)
    gated = int(events["gated"].sum())
    calls = int(events["vlm_called"].sum())
    skip_pct = (100.0 * (sampled - gated) / sampled) if sampled else 0.0
    clip_dur = float(events["video_ts"].max()) if not events.empty else 0.0

    left, right = st.columns([7, 5], gap="large")
    with left:
        eyebrow("Annotated footage", first=True)
        if video_path.exists():
            st.video(str(video_path))
            st.markdown(
                f'<div class="chips">'
                f'<span class="chip"><b>{clock(clip_dur)}</b> captured</span>'
                f'<span class="chip"><b>{sampled}</b> frames sampled</span>'
                f'<span class="chip"><b>{skip_pct:.0f}%</b> filtered free</span>'
                f'<span class="chip"><b>{calls}</b> paid calls</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="note">No annotated video was stored for this run.</div>', unsafe_allow_html=True)

    with right:
        eyebrow("Visit log", first=True)
        if episodes:
            total_dwell = sum(e["dwell_s"] for e in episodes)
            total_idle = sum(e["idle_s"] for e in episodes)
            total_move = sum(e["moving_s"] for e in episodes)
            idle_pct = (100.0 * total_idle / total_dwell) if total_dwell else 0.0
            tiles(
                [
                    ("Visits", str(len(episodes)), "distinct presences", False),
                    ("Dwell", clock(total_dwell), "time in shot", False),
                    ("Idle share", f"{idle_pct:.0f}%", f"{clock(total_idle)} stationary", True),
                ]
            )
            mv = (100.0 * total_move / total_dwell) if total_dwell else 0
            st.markdown(
                f'<div class="split"><div class="mv" style="width:{mv:.1f}%"></div>'
                f'<div class="id" style="width:{100 - mv:.1f}%"></div></div>'
                f'<div class="split-legend"><span><span class="sw" style="background:{GREEN}"></span>Moving {clock(total_move)}</span>'
                f'<span><span class="sw" style="background:{AMBER}"></span>Idle {clock(total_idle)}</span></div>',
                unsafe_allow_html=True,
            )
            log = pd.DataFrame(episodes)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Vehicle": log["plate"],
                        "In": log["start_ts"].map(clock),
                        "Out": log["end_ts"].map(clock),
                        "Dwell": log["dwell_s"].map(clock),
                        "Idle": log["idle_s"].map(clock),
                        "Conf.": log["confidence"].map(lambda c: f"{float(c):.0%}"),
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            unread = sum(1 for e in episodes if e["plate"] == "UNREAD")
            if unread:
                st.caption(
                    f"Plates were illegible at this distance, so {'the visit is' if unread == 1 else f'{unread} visits are'} "
                    "logged as UNREAD rather than guessed."
                )
        else:
            looked = events[(events["vlm_called"] == 1) & (events["error"].isna())]
            scenes = [s for s in looked["scene"].dropna().tolist() if s]
            said = f'<span class="quote">“{html.escape(scenes[-1])}”</span>' if scenes else "nothing it could classify"
            st.markdown(
                f'<div class="note"><strong>No road vehicles or trains in frame.</strong><br/>'
                f"The gate opened {gated} times and the model looked {len(looked)} times. Its last read: {said}.<br/><br/>"
                "Ships and cranes are outside the vehicle schema, so this capture is logged as an idle quay "
                "rather than padded with guesses.</div>",
                unsafe_allow_html=True,
            )

    eyebrow("Frame-by-frame activity")
    st.altair_chart(styled(build_activity_strip(events)), width="stretch", theme=None)

    render_gate_events(run, events)


def render_gate_events(run: dict, events: pd.DataFrame) -> None:
    """Annotated stills, each paired with the gate event it was rendered from."""
    frames_dir = Path(str(run.get("keyframes") or ""))
    stills = sorted(frames_dir.glob("frame_*.png")) if frames_dir.is_dir() else []
    if not stills:
        return
    gated = events[events["gated"] == 1].sort_values("video_ts").to_dict("records")
    # render_annotation saves one still per gated frame, in time order. Only pair
    # them when the counts agree; otherwise show the stills without claims.
    paired = len(gated) == len(stills)
    items = list(zip(stills, gated)) if paired else [(s, None) for s in stills]

    def rank(item):
        ev = item[1]
        if ev is None:
            return 3
        o = outcome_of(ev)
        return {"Vehicle confirmed": 0, "No vehicle": 1, "API error (logged)": 2}.get(o, 3)

    chosen = sorted(items, key=rank)[:6]
    chosen.sort(key=lambda it: (it[1] or {}).get("video_ts", 0.0) if it[1] else 0.0)

    eyebrow("Gate events · what the model saw")
    for start in range(0, len(chosen), 3):
        cols = st.columns(3, gap="medium")
        for col, (path, ev) in zip(cols, chosen[start : start + 3]):
            col.image(str(path), width="stretch")
            if ev is None:
                continue
            o = outcome_of(ev)
            if o == "Vehicle confirmed":
                tag = f'<span class="tag tag-hit">{html.escape(str(ev.get("vehicle_type") or "vehicle").upper())} {float(ev.get("confidence") or 0):.0%}</span>'
                body = html.escape(str(ev.get("scene") or ""))
            elif o == "No vehicle":
                tag = '<span class="tag tag-none">NO VEHICLE</span>'
                body = html.escape(str(ev.get("scene") or ""))
            elif o == "API error (logged)":
                tag = '<span class="tag tag-err">API 503</span>' if "503" in str(ev.get("error")) else '<span class="tag tag-err">API ERROR</span>'
                body = "Model unavailable. Logged as an error, not retried or filled in."
            else:
                tag = '<span class="tag tag-skip">MOTION</span>'
                body = "Gate opened inside the cadence window, so no paid call was made."
            col.markdown(
                f'<div class="ev"><div class="ev-head"><span class="ev-t">T+{clock(float(ev["video_ts"]))}</span>{tag}</div>{body}</div>',
                unsafe_allow_html=True,
            )


def render_gate(run: dict, events: pd.DataFrame) -> None:
    sampled = len(events)
    gated = int(events["gated"].sum())
    calls = int(events["vlm_called"].sum())
    detected = int((events["vehicle_present"] == 1).sum())
    errors = events[events["error"].notna() & (events["error"] != "dry-run")]
    filtered = (100.0 * (sampled - calls) / sampled) if sampled else 0.0
    ok_calls = calls - len(errors[errors["vlm_called"] == 1])

    eyebrow("This capture", first=True)
    tiles(
        [
            ("Frames sampled", f"{sampled:,}", "examined locally", False),
            ("Never sent to the model", f"{filtered:.0f}%", f"{sampled - calls} of {sampled} frames", True),
            ("Paid VLM calls", f"{calls:,}", f"{len(errors)} returned errors" if len(errors) else "all answered", False),
            ("Hit rate", f"{100 * detected / ok_calls:.0f}%" if ok_calls else "—", "answered calls with a vehicle", False),
        ]
    )

    left, right = st.columns([5, 7], gap="large")
    with left:
        eyebrow("Decision funnel")
        steps = [
            ("Frames sampled", sampled, "#334155"),
            ("Passed motion gate", gated, AMBER),
            ("Sent to VLM", calls, ORANGE),
            ("Vehicle confirmed", detected, GREEN),
        ]
        top = max(sampled, 1)
        rows = "".join(
            f'<div class="funnel-row"><div class="funnel-label">{lbl}</div>'
            f'<div class="funnel-track"><div class="funnel-bar" style="width:{max(2.0, 100 * n / top):.1f}%;background:{c}">&nbsp;</div></div>'
            f'<div class="funnel-val">{n}</div></div>'
            for lbl, n, c in steps
        )
        st.markdown(rows, unsafe_allow_html=True)

        eyebrow("Projected at 24/7 for 30 days")
        dur = float(run.get("duration") or (events["video_ts"].max() if not events.empty else 0) or 0)
        cost_k = st.number_input(
            "Assumed cost per 1,000 VLM calls (USD)", min_value=0.0, max_value=100.0, value=0.10, step=0.05, format="%.2f",
            help="Set this to your model's real image pricing. The projection only scales this run's measured rates.",
        )
        if dur > 0 and sampled:
            month = 30 * 24 * 3600
            naive = sampled / dur * month
            gated_calls = calls / dur * month
            tiles(
                [
                    ("Send every frame", f"{naive / 1e6:.2f}M", f"${naive / 1000 * cost_k:,.0f} / month", False),
                    ("With the gate", f"{gated_calls / 1e6:.2f}M", f"${gated_calls / 1000 * cost_k:,.0f} / month", True),
                ]
            )
            st.caption(
                f"Scaled from this run: {sampled} frames and {calls} calls in {dur:.0f}s. "
                "A short capture of a busy scene understates savings on a quiet overnight yard."
            )

    with right:
        eyebrow("Motion score against the gate")
        thresh = run.get("gate_threshold")
        st.altair_chart(
            styled(build_motion_chart(events, float(thresh) if thresh is not None else None)),
            width="stretch",
            theme=None,
        )
        st.caption("Everything under the orange line stayed local and cost nothing. Dots are paid calls and what they returned.")

    eyebrow("Model audit log")
    log = events[events["vlm_called"] == 1][["video_ts", "vehicle_type", "plate_text", "confidence", "scene", "error"]].copy()
    if log.empty:
        st.caption("No paid calls in this run.")
    else:
        log["Outcome"] = [outcome_of({**r, "vlm_called": 1}) for r in events[events["vlm_called"] == 1].to_dict("records")]
        log["Time"] = log["video_ts"].map(clock)
        log["Plate"] = log["plate_text"].fillna("").replace("", "UNREAD")
        log.loc[log["Outcome"] != "Vehicle confirmed", "Plate"] = ""
        log["Note"] = log["scene"].fillna("")
        log.loc[log["Outcome"] == "API error (logged)", "Note"] = "503: model unavailable, logged and not retried"
        st.dataframe(
            log[["Time", "Outcome", "vehicle_type", "Plate", "confidence", "Note"]].rename(
                columns={"vehicle_type": "Type", "confidence": "Confidence"}
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent"),
            },
        )


def render_live_monitor() -> None:
    eyebrow("Connect to a camera", first=True)
    st.markdown(
        '<div class="note">Watch the gate and the model work frame by frame on a real public camera, '
        "or record a full audit run that saves an annotated H.264 video and a SQLite trail. "
        "Resolving a YouTube live stream takes about 6 seconds before the first frame appears.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    live_mode = st.radio(
        "Mode",
        ["Watch live (stream to this page)", "Record an audit run (saves H.264 + SQLite)"],
        horizontal=True,
    )
    preset = st.selectbox("Camera", list(SOURCES))
    spec = SOURCES[preset]
    kind, place, why = site_for({"source": spec["url"]})
    if why:
        st.caption(f"{place} — {why}")
    custom = st.text_input("Or paste a stream URL, snapshot URL or camera index", value="", placeholder="https://…")
    source = custom.strip() or str(spec["url"])

    c1, c2, c3 = st.columns(3)
    duration = c1.slider("Duration (s)", 15, 180, 30, 15)
    cadence = c2.slider("Seconds between paid calls", 2, 30, 4, 1)
    threshold = c3.number_input("Gate threshold", min_value=0.5, max_value=30.0, value=float(spec["threshold"]), step=0.5)

    o1, o2, o3 = st.columns(3)
    zones = ["none"] + [p.relative_to(REPO).as_posix() for p in sorted((REPO / "data").glob("zone*.json"))]
    default_zone = str(spec["zone"])
    zone = o1.selectbox("Zone", zones, index=zones.index(default_zone) if default_zone in zones else 0)
    auto_thresh = o2.checkbox("Auto-calibrate threshold", value=False, help="Estimate the noise floor from the first 8 frames.")
    night_guard = o3.checkbox("Night / low-contrast guard", value=True, help="Skip dark or washed-out frames before paying for a call.")

    if live_mode.startswith("Watch"):
        vlm_budget = st.slider("Paid call budget (0 = local gate only, free)", 0, 15, 4, 1)
        if st.button("Start live monitor", type="primary"):
            _run_live_monitor(preset, source, duration, cadence, threshold, zone, night_guard, vlm_budget)
    else:
        _run_recorded_capture(source, duration, cadence, threshold, zone, auto_thresh, night_guard)


def _run_live_monitor(preset, source, duration, cadence, threshold, zone, night_guard, vlm_budget) -> None:
    import cv2
    import numpy as np
    import supervision as sv

    import auditor
    import ingest

    status_box = st.status(f"Connecting to {preset}…", expanded=True)
    status_box.write("Resolving the live stream (yt-dlp + CamGear)…")

    client = None
    if vlm_budget > 0 and os.getenv("GEMINI_API_KEY"):
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    elif vlm_budget > 0:
        status_box.write("GEMINI_API_KEY is not set, so only the free local gate will run.")

    kpi_slot = st.empty()
    vp_col, log_col = st.columns([3, 2], gap="large")
    frame_slot = vp_col.empty()
    log_slot = log_col.empty()

    try:
        src_obj = ingest.open_source(source)
    except (SystemExit, Exception) as exc:
        status_box.update(label="Could not connect to the stream", state="error")
        st.error(f"Could not open the stream: {exc}")
        return

    status_box.write("Connected. Sampling frames through the motion gate…")
    status_box.update(label="Live monitoring…", state="running")
    gate_obj = auditor.MotionGate(threshold=threshold)
    sampled_n = gated_n = calls_n = det_n = 0
    last_call = -1e9
    last_box = None
    last_label = ""
    live_logs: list[str] = []
    zone_ann = None
    box_ann = sv.BoxAnnotator(thickness=2, color=auditor.SV_CYAN)
    lbl_ann = sv.LabelAnnotator(color=auditor.SV_CYAN, text_color=auditor.SV_INK, text_scale=0.5, text_thickness=1, text_padding=6)

    try:
        for vts, frame in auditor.iter_frames(src_obj, 1.5, float(duration)):
            sampled_n += 1
            h, w = frame.shape[:2]
            if zone != "none" and zone_ann is None:
                zone_obj, _, _ = auditor._load_zone(REPO / zone, w, h)
                zone_ann = sv.PolygonZoneAnnotator(zone=zone_obj, color=auditor.SV_AMBER, thickness=2, display_in_zone_count=False)

            moved, score = gate_obj.tripped(frame)
            if moved:
                gated_n += 1
                usable = True
                if night_guard:
                    usable, _, _ = auditor.frame_quality(frame, min_brightness=28.0, min_contrast=14.0)
                if usable and client is not None and calls_n < vlm_budget and (vts - last_call) >= cadence:
                    last_call = vts
                    calls_n += 1
                    try:
                        det = auditor.analyse(client, auditor.DEFAULT_MODEL, frame)
                        if det.vehicle_present:
                            det_n += 1
                            plate = det.plate_text.strip().upper() or "UNREAD"
                            last_label = f"{det.vehicle_type.upper()} · {plate} {det.confidence:.0%}"
                            if len(det.box_2d) == 4:
                                y0, x0, y1, x1 = det.box_2d
                                last_box = np.array([[x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h]], dtype=np.float32)
                            live_logs.insert(0, f"`T+{clock(vts)}` **{det.vehicle_type}** {det.confidence:.0%} — {det.scene}")
                        else:
                            last_box = None
                            live_logs.insert(0, f"`T+{clock(vts)}` no vehicle — {det.scene}")
                    except Exception as exc:
                        live_logs.insert(0, f"`T+{clock(vts)}` API error `{type(exc).__name__}`, logged")

            vis = frame.copy()
            if zone_ann is not None:
                vis = zone_ann.annotate(vis)
            if last_box is not None:
                d_sv = sv.Detections(xyxy=last_box, class_id=np.array([0]))
                vis = box_ann.annotate(vis, d_sv)
                vis = lbl_ann.annotate(vis, d_sv, labels=[last_label])
            auditor._panel(
                vis, 16, 16,
                [
                    ("LIVE MONITOR", auditor.CYAN),
                    (f"T+{clock(vts)}  GATE: {'MOVING' if moved else 'STATIC'}  {score:.1f}", auditor.WHITE if moved else (160, 160, 160)),
                    (f"CALLS {calls_n}/{vlm_budget}  VEHICLES {det_n}", auditor.AMBER),
                ],
            )
            frame_slot.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), width="stretch")

            skip_now = (100.0 * (sampled_n - gated_n) / sampled_n) if sampled_n else 0.0
            with kpi_slot.container():
                tiles(
                    [
                        ("Elapsed", clock(vts), f"of {clock(duration)}", False),
                        ("Filtered free", f"{skip_now:.0f}%", f"{sampled_n - gated_n} of {sampled_n} frames", True),
                        ("Motion", f"{score:.1f}", "moving" if moved else "static", False),
                        ("Calls / hits", f"{calls_n} / {det_n}", f"budget {vlm_budget}", False),
                    ]
                )
            log_slot.markdown(
                "**Model reads**\n\n" + ("\n\n".join(live_logs[:8]) if live_logs else "_Waiting for motion above the threshold…_")
            )
    except Exception as exc:
        status_box.update(label="Stream interrupted", state="error")
        st.error(f"The stream stopped: {exc}")
    else:
        status_box.update(
            label=f"Done: {sampled_n} frames, {gated_n} past the gate, {calls_n} calls, {det_n} vehicles",
            state="complete",
        )
    finally:
        src_obj.close()


def _run_recorded_capture(source, duration, cadence, threshold, zone, auto_thresh, night_guard) -> None:
    stamp = datetime.now().strftime("%H%M%S")
    command = [
        sys.executable, "auditor.py",
        "--source", source, "--mode", "live", "--duration", str(duration),
        "--gate-fps", "2", "--gate-threshold", str(threshold), "--cadence", str(cadence),
        "--max-calls", str(max(2, int(duration / cadence) + 2)),
        "--save-frames", f"out/live_frames_{stamp}", "--frames-dir", f"out/live_keyframes_{stamp}",
        "--annotate", f"out/live_{stamp}.mp4",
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
        if command[i].startswith("--") and i + 1 < len(command) and not command[i + 1].startswith("--"):
            lines.append(f"{command[i]} {quote(command[i + 1])}")
            i += 2
        else:
            lines.append(quote(command[i]))
            i += 1
    with st.expander("Equivalent PowerShell command"):
        st.code(" `\n  ".join(lines), language="powershell")

    if st.button("Record audit run", type="primary"):
        with st.status("Capturing from the live source…", expanded=True) as status:
            try:
                proc = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, timeout=duration + 300)
            except subprocess.TimeoutExpired:
                status.update(label="Capture timed out", state="error")
                st.error("The capture exceeded its time budget and was stopped.")
                return
            output = (proc.stdout or "")[-6000:]
            if proc.stderr:
                output += "\n--- stderr ---\n" + proc.stderr[-3000:]
            st.code(output or "(no output)", language="text")
            if proc.returncode == 0:
                status.update(label="Capture finished", state="complete")
                st.success("Saved and transcoded to H.264. Reload the page to see it in the feed list.")
            else:
                status.update(label="Capture failed", state="error")
                st.error(f"auditor.py exited with code {proc.returncode}. Nothing was substituted for missing frames.")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    inject_styles()

    if not DB.exists():
        render_brand(0)
        st.warning(f"No database at `{DB}`. Run `auditor.py` first.")
        return
    mtime = DB.stat().st_mtime
    all_events = load_events(str(DB), mtime)
    if all_events.empty:
        render_brand(0)
        st.info("The database is empty. Run the auditor to populate it.")
        return

    all_catalog = build_run_catalog(all_events, load_runs_table(str(DB), mtime), load_last_run())
    hits_by_run = all_events[all_events["vehicle_present"] == 1].groupby("run_id").size().to_dict()
    live_runs = [r for r in all_catalog if str(r.get("mode", "")).lower() == "live"]

    with st.sidebar:
        st.markdown('<div class="side-title">Display</div>', unsafe_allow_html=True)
        show_all = st.toggle("Include replay & legacy runs", value=not bool(live_runs))

    catalog = all_catalog if show_all else (live_runs or all_catalog)
    # Strongest evidence first: live before replay, then most confirmed detections.
    catalog = sorted(
        catalog,
        key=lambda r: (str(r.get("mode", "")).lower() != "live", -hits_by_run.get(str(r["run_id"]), 0)),
    )

    render_brand(len(live_runs))

    # fleet-wide ribbon, live captures only
    live_ids = {str(r["run_id"]) for r in live_runs}
    live_ev = all_events[all_events["run_id"].isin(live_ids)]
    if not live_ev.empty:
        n = len(live_ev)
        c = int(live_ev["vlm_called"].sum())
        tiles(
            [
                ("Live captures", str(len(live_runs)), "ports · rail · border", False),
                ("Frames analysed", f"{n:,}", "all checked locally", False),
                ("Kept off the paid API", f"{100 * (n - c) / n:.0f}%", f"{n - c} of {n} frames", True),
                ("Vehicles confirmed", str(int((live_ev["vehicle_present"] == 1).sum())), f"from {c} paid calls", False),
            ]
        )

    render_about()

    eyebrow("Camera feed")
    ids = [str(r["run_id"]) for r in catalog]
    by_id = {str(r["run_id"]): r for r in catalog}
    with st.container(key="feedswitch"):
        selected_id = st.radio(
            "Camera feed",
            options=ids,
            format_func=lambda rid: run_label(by_id[rid], hits_by_run.get(rid, 0)),
            horizontal=True,
            label_visibility="collapsed",
        )
    run = by_id[selected_id]
    events = all_events[all_events["run_id"] == selected_id]
    episodes = build_episodes(events)

    with st.sidebar:
        st.markdown('<div class="side-title">Export this run</div>', unsafe_allow_html=True)
        st.download_button(
            "Events CSV", data=events.to_csv(index=False).encode("utf-8"),
            file_name=f"ops_auditor_events_{selected_id}.csv", mime="text/csv", width="stretch",
        )
        if episodes:
            st.download_button(
                "Visits CSV", data=pd.DataFrame(episodes).to_csv(index=False).encode("utf-8"),
                file_name=f"ops_auditor_visits_{selected_id}.csv", mime="text/csv", width="stretch",
            )
        st.markdown(
            f'<div class="side-foot" style="margin-top:1.4rem">'
            f"{len(all_catalog)} runs in <code>{DB.name}</code>. Every sampled frame is logged, "
            f'including the ones the gate kept away from the model.<br/><br/><a href="{REPO_URL}" target="_blank">GitHub repository ↗</a></div>',
            unsafe_allow_html=True,
        )

    render_run_header(run)

    feed, gate, live = st.tabs(["Feed & visits", "Gate economics", "Live monitor"])
    with feed:
        render_feed(run, events, episodes)
    with gate:
        render_gate(run, events)
    with live:
        render_live_monitor()


if __name__ == "__main__":
    main()
