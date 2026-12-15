#!/usr/bin/env python3
"""Motion-gated vision auditor for yard / gate / dock footage.

    ingest --> motion gate (OpenCV, local, free) --> cloud VLM (motion only) --> SQLite

The gate exists to protect the budget. Static footage -- an empty yard, parked
trailers, rain on a lens -- never reaches the paid API. Whatever does reach it
comes back as validated JSON, so the result is a queryable table rather than a
pile of prose.

No local model weights. The only heavy lifting is done in the cloud, so this
runs comfortably in a couple of hundred megabytes of RAM.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is convenient, not required
    pass

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_DB = os.getenv("AUDITOR_DB", "data/auditor.db")

PROMPT = (
    "You are auditing a logistics yard camera frame. Report only what is "
    "visible. If the frame is empty, or shows weather, foliage or a lens "
    "obstruction, set vehicle_present to false and vehicle_type to 'none'. "
    "Read the registration or fleet number only if it is legible; otherwise "
    "leave plate_text empty and set plate_readable to false. Never guess a "
    "plate from a blurry frame."
)


class Detection(BaseModel):
    """The schema the VLM must satisfy. Anything else is rejected."""

    vehicle_present: bool = Field(description="True if a road vehicle is clearly visible")
    vehicle_type: str = Field(description="truck, van, car, forklift or none")
    plate_readable: bool = Field(description="True only if the plate/fleet number is legible")
    plate_text: str = Field(default="", description="Registration or fleet number, empty if unreadable")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in this reading")
    scene: str = Field(default="", description="Short phrase describing the scene")


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT    NOT NULL,
    video_ts        REAL    NOT NULL,
    wall_ts         TEXT    NOT NULL,
    motion_score    REAL    NOT NULL,
    gated           INTEGER NOT NULL,
    vlm_called      INTEGER NOT NULL,
    vehicle_present INTEGER,
    vehicle_type    TEXT,
    plate_text      TEXT,
    confidence      REAL,
    scene           TEXT,
    error           TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events (run_id);
"""


class MotionGate:
    """Frame differencing on a small greyscale copy.

    Cheap enough to run on every sampled frame: one resize, one blur, one
    absolute difference. A high score means something moved, which is the only
    time it is worth paying a vision model to look.
    """

    def __init__(self, threshold: float = 2.5, width: int = 320) -> None:
        self.threshold = threshold
        self.width = width
        self._prev: np.ndarray | None = None

    def score(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        scale = self.width / float(w)
        small = cv2.resize(
            frame, (self.width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        if self._prev is None:
            self._prev = grey
            return 0.0

        diff = cv2.absdiff(self._prev, grey)
        self._prev = grey
        return float(diff.mean())

    def tripped(self, frame: np.ndarray) -> tuple[bool, float]:
        score = self.score(frame)
        return score >= self.threshold, score


def iter_frames(cap: cv2.VideoCapture, gate_fps: float):
    """Yield (video_seconds, frame) at roughly gate_fps, skipping the rest.

    grab() decodes without converting, so the skipped frames are cheap.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    step = max(1, int(round(fps / max(gate_fps, 0.01))))

    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield idx / fps, frame
        idx += 1


def analyse(client, model: str, frame: np.ndarray) -> Detection:
    """One VLM call, constrained to the Detection schema."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("could not JPEG-encode the frame")

    from google.genai import types

    image = types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")
    response = client.models.generate_content(
        model=model,
        contents=[PROMPT, image],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Detection,
            temperature=0.0,
        ),
    )
    return Detection.model_validate_json(response.text)


def insert(conn: sqlite3.Connection, **row) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT INTO events ({cols}) VALUES ({marks})", tuple(row.values()))


def run(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)

    client = None
    if not args.dry_run:
        if not os.getenv("GEMINI_API_KEY"):
            sys.exit("GEMINI_API_KEY is not set. Use --dry-run to test the gate alone.")
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        sys.exit(f"Could not open source: {args.source}")

    gate = MotionGate(threshold=args.gate_threshold)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    sampled = gated = calls = 0
    last_call_ts = -1e9
    started = time.time()

    try:
        for video_ts, frame in iter_frames(cap, args.gate_fps):
            sampled += 1
            moved, score = gate.tripped(frame)
            wall = datetime.now(timezone.utc).isoformat(timespec="seconds")

            if not moved:
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=0,
                    vlm_called=0,
                )
                continue

            gated += 1

            # Cadence: minimum seconds of footage between two paid calls.
            if video_ts - last_call_ts < args.cadence:
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=1,
                    vlm_called=0,
                )
                continue

            if calls >= args.max_calls:
                break

            if args.dry_run:
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=1,
                    vlm_called=0,
                    error="dry-run",
                )
                last_call_ts = video_ts
                continue

            last_call_ts = video_ts
            calls += 1
            try:
                det = analyse(client, args.model, frame)
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=1,
                    vlm_called=1,
                    vehicle_present=int(det.vehicle_present),
                    vehicle_type=det.vehicle_type,
                    plate_text=det.plate_text.strip().upper(),
                    confidence=det.confidence,
                    scene=det.scene,
                )
            except Exception as exc:  # a bad frame must not kill the run
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=1,
                    vlm_called=1,
                    error=f"{type(exc).__name__}: {exc}"[:400],
                )
            conn.commit()
            print(
                f"  t={video_ts:8.1f}s  motion={score:5.1f}  calls={calls}",
                flush=True,
            )

            if args.limit and sampled >= args.limit:
                break
    finally:
        cap.release()
        conn.commit()

    elapsed = time.time() - started
    print(
        f"\nrun {run_id}: sampled={sampled} motion_gated={gated} "
        f"vlm_calls={calls} elapsed={elapsed:.1f}s"
    )
    if sampled:
        print(f"gate skipped {100 * (sampled - gated) / sampled:.0f}% of sampled frames")
    print(f"db: {db_path.resolve()}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Motion-gated vision auditor")
    p.add_argument("--source", required=True, help="video file, RTSP URL or device index")
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite path (default {DEFAULT_DB})")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"VLM model (default {DEFAULT_MODEL})")
    p.add_argument("--gate-fps", type=float, default=2.0, help="frames/s examined by the gate")
    p.add_argument("--gate-threshold", type=float, default=2.5, help="motion score that counts as movement")
    p.add_argument("--cadence", type=float, default=15.0, help="minimum video-seconds between VLM calls")
    p.add_argument("--max-calls", type=int, default=200, help="hard stop on paid calls for this run")
    p.add_argument("--limit", type=int, default=0, help="stop after N sampled frames (0 = no limit)")
    p.add_argument("--dry-run", action="store_true", help="exercise the gate without calling the API")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
