#!/usr/bin/env python3
"""Motion-gated vision auditor for yard / gate / dock footage.

    ingest --> motion gate (OpenCV, local, free) --> cloud VLM (motion only) --> SQLite
                                                          |
                                            annotated video with boxes + dwell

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
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from episodes import build_episodes, episode_at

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
    "obstruction, set vehicle_present to false, vehicle_type to 'none' and "
    "leave box_2d empty. Read the registration or fleet number only if it is "
    "legible; otherwise leave plate_text empty and set plate_readable to "
    "false. Never guess a plate from a blurry frame. When a vehicle is "
    "present, return its bounding box as [ymin, xmin, ymax, xmax] normalised "
    "to 0-1000."
)

CYAN = (255, 230, 0)
AMBER = (0, 190, 255)
WHITE = (245, 245, 245)
INK = (16, 18, 22)


class Detection(BaseModel):
    """The schema the VLM must satisfy. Anything else is rejected."""

    vehicle_present: bool = Field(description="True if a road vehicle is clearly visible")
    vehicle_type: str = Field(description="truck, van, car, forklift or none")
    plate_readable: bool = Field(description="True only if the plate/fleet number is legible")
    plate_text: str = Field(default="", description="Registration or fleet number, empty if unreadable")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in this reading")
    scene: str = Field(default="", description="Short phrase describing the scene")
    box_2d: list[float] = Field(
        default_factory=list,
        description="Bounding box [ymin, xmin, ymax, xmax] normalised to 0-1000; empty if no vehicle",
    )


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
    box_y0          REAL,
    box_x0          REAL,
    box_y1          REAL,
    box_x1          REAL,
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
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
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


# --------------------------------------------------------------------------- #
# annotation
# --------------------------------------------------------------------------- #


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def _panel(img, x: int, y: int, lines: list[tuple[str, tuple[int, int, int]]], pad=12, scale=0.5):
    """Draw a translucent dark panel with left-aligned rows of text."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    # getTextSize returns ((width, height), baseline) -- the height is [0][1],
    # not [1], which is the baseline and is always 1 for a thin stroke.
    sizes = [cv2.getTextSize(t, font, scale, 1)[0] for t, _ in lines]
    gap = 10
    height = sum(h + gap for _, h in sizes) + pad
    w = max((wd for wd, _ in sizes), default=0) + pad * 2

    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + height), INK, -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)

    cy = y + pad + sizes[0][1]
    for (text, colour), (_, h) in zip(lines, sizes):
        cv2.putText(img, text, (x + pad, cy), font, scale, colour, 1, cv2.LINE_AA)
        cy += h + gap


def _brackets(img, x0: int, y0: int, x1: int, y1: int, colour) -> None:
    arm = max(10, int(min(x1 - x0, y1 - y0) * 0.25))
    t = 3
    for (px, py, dx, dy) in (
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ):
        cv2.line(img, (px, py), (px + dx * arm, py), colour, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * arm), colour, t, cv2.LINE_AA)


def _chip(img, x: int, y: int, text: str, colour, width: int = 0) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.52, 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    if width:
        x = max(0, min(x, width - tw - 18))
    top = max(0, y - th - 12)
    cv2.rectangle(img, (x, top), (x + tw + 16, top + th + 12), colour, -1)
    cv2.putText(
        img, text, (x + 8, top + th + 3), font, scale, INK, thick, cv2.LINE_AA
    )


def render_annotation(
    source: str,
    conn: sqlite3.Connection,
    run_id: str,
    out_path: Path,
    gate_fps: float,
    box_hold: float,
    frames_dir: Path | None = None,
    gap_s: float = 60.0,
) -> Path:
    """Re-walk the footage and draw what the auditor concluded."""
    ev = pd.read_sql_query(
        "SELECT * FROM events WHERE run_id = ? ORDER BY video_ts", conn, params=(run_id,)
    )
    episodes = build_episodes(ev, gap_s=gap_s)
    gated_ts = sorted(ev.loc[ev["gated"] == 1, "video_ts"].tolist())

    dets = ev[(ev["vlm_called"] == 1) & (ev["error"].isna())]
    dets = dets[dets["box_y0"].notna()].sort_values("video_ts")
    det_list = dets.to_dict("records")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not reopen source for annotation: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), gate_fps, (width, height)
    )
    if not writer.isOpened():
        raise SystemExit("could not open the annotation video writer (is mp4v available?)")

    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    total = int(ev["vlm_called"].sum())
    saved = 0
    last_det: dict | None = None

    try:
        for video_ts, frame in iter_frames(cap, gate_fps):
            ep = episode_at(episodes, video_ts)

            # newest detection at or before this frame
            while det_list and det_list[0]["video_ts"] <= video_ts:
                last_det = det_list.pop(0)

            moving_now = any(abs(t - video_ts) < 1e-6 for t in gated_ts)

            shown = None
            if last_det is not None:
                age = video_ts - last_det["video_ts"]
                # Hold the last box while the shot is static and a visit is open.
                # Once the gate reports movement the box is stale within a second,
                # so it is only shown briefly rather than dragged across the frame.
                if age <= box_hold or (ep is not None and not moving_now):
                    shown = last_det

            # HUD first, so the detection overlay always sits on top of it.
            lines = [
                ("OPS AUDITOR", CYAN),
                (
                    f"T+{_clock(video_ts)}   GATE: {'MOVING' if moving_now else 'STATIC'}",
                    WHITE if moving_now else (150, 150, 150),
                ),
                (f"VLM CALLS: {total}", (200, 200, 200)),
            ]
            if ep:
                elapsed = video_ts - ep["start_ts"]
                ticks = bisect_right(gated_ts, video_ts) - bisect_left(gated_ts, ep["start_ts"])
                moving = max(0.0, min(ticks * (1.0 / gate_fps), elapsed))
                idle = max(0.0, elapsed - moving)
                lines += [
                    (f"VISIT  {ep['plate']}", CYAN),
                    (
                        f"DWELL {_clock(elapsed)}  IDLE {_clock(idle)}  MOVING {_clock(moving)}",
                        AMBER if idle > moving else WHITE,
                    ),
                ]
            _panel(frame, 16, 16, lines)

            if shown is not None:
                b = (shown["box_y0"], shown["box_x0"], shown["box_y1"], shown["box_x1"])
                x0 = max(0, min(width - 1, int(b[1] / 1000 * width)))
                y0 = max(0, min(height - 1, int(b[0] / 1000 * height)))
                x1 = max(0, min(width - 1, int(b[3] / 1000 * width)))
                y1 = max(0, min(height - 1, int(b[2] / 1000 * height)))
                if x1 > x0 and y1 > y0:
                    _brackets(frame, x0, y0, x1, y1, CYAN)
                    plate = str(shown["plate_text"] or "").strip().upper() or "UNREAD PLATE"
                    conf = shown["confidence"]
                    label = f"{plate}  {conf:.0%}" if isinstance(conf, float) else plate
                    # When the box reaches into the HUD corner, label its lower
                    # edge instead of its top so the two never stack.
                    chip_y = y0 if y0 > 150 else y1
                    _chip(frame, x0, chip_y, label, CYAN, width=width)

            writer.write(frame)

            if frames_dir and moving_now and saved < 40:
                cv2.imwrite(str(frames_dir / f"frame_{saved:03d}.png"), frame)
                saved += 1
    finally:
        cap.release()
        writer.release()

    print(f"annotated video: {out_path}  ({saved} frames exported)")
    return out_path


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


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
    first_sample = True
    started = time.time()

    try:
        for video_ts, frame in iter_frames(cap, args.gate_fps):
            sampled += 1
            moved, score = gate.tripped(frame)
            wall = datetime.now(timezone.utc).isoformat(timespec="seconds")

            # One look at startup, regardless of motion. Without it a truck that
            # is already parked when the camera comes up is invisible until it
            # moves, and its visit is reported as starting far too late.
            is_probe = first_sample and args.probe_start and not args.dry_run
            first_sample = False

            if not moved and not is_probe:
                insert(
                    conn,
                    run_id=run_id,
                    video_ts=video_ts,
                    wall_ts=wall,
                    motion_score=score,
                    gated=0,
                    vlm_called=0,
                )
                if args.limit and sampled >= args.limit:
                    break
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
                if args.limit and sampled >= args.limit:
                    break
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
                box = det.box_2d if len(det.box_2d) == 4 else [None] * 4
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
                    box_y0=box[0],
                    box_x0=box[1],
                    box_y1=box[2],
                    box_x1=box[3],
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

    if args.annotate:
        render_annotation(
            args.source,
            conn,
            run_id,
            Path(args.annotate),
            args.gate_fps,
            args.box_hold,
            Path(args.frames_dir) if args.frames_dir else None,
            args.gap,
        )

    conn.close()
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
    p.add_argument(
        "--probe-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="always analyse the first frame, so a vehicle already parked at startup is not invisible",
    )
    p.add_argument("--annotate", default="", help="write an annotated MP4 with boxes and dwell clocks")
    p.add_argument("--frames-dir", default="", help="also export annotated PNGs of moving frames")
    p.add_argument("--box-hold", type=float, default=2.0, help="hold a box this long after its detection")
    p.add_argument("--gap", type=float, default=60.0, help="gap in seconds that still counts as one visit")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
