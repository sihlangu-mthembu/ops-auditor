"""Turn a stream of point detections into visits.

A "visit" is a contiguous run of the same plate, tolerating gaps. The gap
tolerance matters: a truck that parks produces one detection on arrival and
the next on departure, because a parked truck generates no motion and the gate
deliberately stays quiet. Closing the episode between those two would report a
visit of zero seconds.
"""

from __future__ import annotations

import statistics
from typing import Any

import pandas as pd

DEFAULT_GAP_S = 60.0


def build_episodes(events: pd.DataFrame, gap_s: float = DEFAULT_GAP_S) -> list[dict[str, Any]]:
    if events is None or events.empty:
        return []

    ev = events.sort_values("video_ts").reset_index(drop=True)

    # Sample interval, used to convert "ticks with motion" into seconds.
    ts = ev["video_ts"].tolist()
    deltas = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    dt = statistics.median(deltas) if deltas else 0.5

    raw: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for row in ev.itertuples():
        plate = str(getattr(row, "plate_text", "") or "").strip().upper() or "UNREAD"
        # Presence is what forms a visit. A truck whose plate cannot be read is
        # still a truck occupying the bay, and its dwell time still matters.
        present = bool(getattr(row, "vehicle_present", 0) == 1)

        if present:
            if cur and plate == cur["plate"] and row.video_ts - cur["last_seen"] <= gap_s:
                cur["last_seen"] = row.video_ts
                cur["detections"] += 1
                cur["confidence"] = max(cur["confidence"], float(row.confidence or 0))
            else:
                if cur:
                    raw.append(cur)
                cur = {
                    "plate": plate,
                    "start": row.video_ts,
                    "last_seen": row.video_ts,
                    "detections": 1,
                    "confidence": float(row.confidence or 0),
                }
        elif cur and row.video_ts - cur["last_seen"] > gap_s:
            raw.append(cur)
            cur = None

    if cur:
        raw.append(cur)

    episodes: list[dict[str, Any]] = []
    for item in raw:
        window = ev[
            (ev["video_ts"] >= item["start"]) & (ev["video_ts"] <= item["last_seen"])
        ]
        dwell = item["last_seen"] - item["start"]
        moving = min(int(window["gated"].sum()) * dt, dwell)
        episodes.append(
            {
                "plate": item["plate"],
                "start_ts": round(item["start"], 2),
                "end_ts": round(item["last_seen"], 2),
                "dwell_s": round(dwell, 1),
                "moving_s": round(moving, 1),
                "idle_s": round(max(dwell - moving, 0.0), 1),
                "detections": item["detections"],
                "confidence": round(item["confidence"], 2),
            }
        )
    return episodes


def episode_at(episodes: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    for ep in episodes:
        if ep["start_ts"] <= t <= ep["end_ts"]:
            return ep
    return None
