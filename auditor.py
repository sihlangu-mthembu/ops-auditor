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
import json
import os
import sqlite3
import statistics
import sys
import time
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from pydantic import BaseModel, Field

import ingest
from episodes import build_episodes, episode_at

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is convenient, not required
    pass

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_DB = os.getenv("AUDITOR_DB", "data/auditor.db")

PROMPT = (
    "You are auditing a traffic or logistics camera frame. Report only what is "
    "visible. If the frame is empty, or shows weather, foliage or a lens "
    "obstruction, set vehicle_present to false, vehicle_type to 'none' and "
    "leave box_2d empty. Count road vehicles, trains, trams and yard equipment; "
    "ignore people. Read the registration or fleet number only if it is "
    "legible; otherwise leave plate_text empty and set plate_readable to "
    "false. Never guess a plate from a blurry frame. When a vehicle is "
    "present, return its bounding box as [ymin, xmin, ymax, xmax] normalised "
    "to 0-1000."
)

CYAN = (255, 230, 0)
AMBER = (0, 190, 255)
WHITE = (245, 245, 245)
INK = (16, 18, 22)

# supervision colours are RGB, not OpenCV BGR.
SV_CYAN = sv.Color(r=0, g=230, b=255)
SV_AMBER = sv.Color(r=255, g=190, b=0)
SV_INK = sv.Color(r=16, g=18, b=22)


class Detection(BaseModel):
    """The schema the VLM must satisfy. Anything else is rejected."""

    vehicle_present: bool = Field(description="True if a vehicle is clearly visible")
    vehicle_type: str = Field(
        description="truck, van, car, bus, train, tram, forklift or none"
    )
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


def iter_frames(source: ingest.Source, gate_fps: float, duration: float = 0.0):
    """Yield (seconds, frame) at roughly gate_fps, stopping after `duration`."""
    for video_ts, frame in source.frames(gate_fps):
        if duration and video_ts > duration:
            break
        yield video_ts, frame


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


def _load_zone(path: Path, width: int, height: int):
    """Load a normalised polygon and build a supervision PolygonZone."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data["polygon"] if isinstance(data, dict) else data
    name = str(data.get("name", "ZONE")) if isinstance(data, dict) else "ZONE"
    points = np.array(
        [[int(round(float(x) * width)), int(round(float(y) * height))] for x, y in raw],
        dtype=np.int32,
    )
    if len(points) < 3:
        raise SystemExit(f"zone needs at least three points: {path}")
    return sv.PolygonZone(
        polygon=points, triggering_anchors=(sv.Position.BOTTOM_CENTER,)
    ), name


def _render_frames(source: str, frames_from: Path | None, gate_fps: float):
    """Yield the frames to annotate: captured stills first, else the source."""
    if frames_from:
        for path in sorted(Path(frames_from).glob("*.jpg"), key=lambda p: float(p.stem)):
            frame = cv2.imread(str(path))
            if frame is not None:
                yield float(path.stem), frame
        return
    src = ingest.open_source(source)
    try:
        yield from iter_frames(src, gate_fps)
    finally:
        src.close()


def render_annotation(
    source: str,
    conn: sqlite3.Connection,
    run_id: str,
    out_path: Path,
    gate_fps: float,
    box_hold: float,
    frames_dir: Path | None = None,
    gap_s: float = 60.0,
    frames_from: Path | None = None,
    zone_path: Path | None = None,
) -> Path:
    """Draw what the auditor concluded, using supervision for the overlays.

    For a live run the original source has moved on, so the frames the auditor
    actually captured are replayed from `frames_from`. The overlay is still
    derived from SQLite; only the pixels come from disk.
    """
    ev = pd.read_sql_query(
        "SELECT * FROM events WHERE run_id = ? ORDER BY video_ts", conn, params=(run_id,)
    )
    episodes = build_episodes(ev, gap_s=gap_s)
    gated_ts = sorted(ev.loc[ev["gated"] == 1, "video_ts"].tolist())

    dets = ev[(ev["vlm_called"] == 1) & (ev["error"].isna())]
    dets = dets[dets["box_y0"].notna()].sort_values("video_ts")
    det_list = dets.to_dict("records")

    if frames_from is None and not Path(source).exists():
        raise SystemExit(
            "a live source cannot be re-read for annotation; capture it with "
            "--save-frames and re-render with --frames-from"
        )

    frames = _render_frames(source, frames_from, gate_fps)
    first = next(frames, None)
    if first is None:
        raise SystemExit("no frames to annotate")
    first_ts, first_frame = first
    height, width = first_frame.shape[:2]

    # Play captured stills back at their true cadence, not at the gate's rate.
    frame_fps = gate_fps
    if frames_from:
        stamps = sorted(float(p.stem) for p in Path(frames_from).glob("*.jpg"))
        deltas = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
        if deltas:
            frame_fps = 1.0 / statistics.median(deltas)
    frame_fps = min(max(frame_fps, 0.2), 30.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), frame_fps, (width, height)
    )
    if not writer.isOpened():
        raise SystemExit("could not open the annotation video writer (is mp4v available?)")

    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    zone = None
    zone_name = "ZONE"
    zone_annotator = None
    if zone_path:
        zone, zone_name = _load_zone(zone_path, width, height)
        zone_annotator = sv.PolygonZoneAnnotator(
            zone=zone,
            color=SV_AMBER,
            thickness=2,
            text_scale=0.45,
            text_thickness=1,
            display_in_zone_count=True,
        )

    box_annotator = sv.BoxAnnotator(thickness=2, color=SV_CYAN)
    label_style = dict(
        color=SV_CYAN,
        text_color=SV_INK,
        text_scale=0.5,
        text_thickness=1,
        text_padding=6,
        smart_position=True,
    )
    label_top = sv.LabelAnnotator(text_position=sv.Position.TOP_LEFT, **label_style)
    # A box that starts behind the HUD gets its label underneath instead, so the
    # dwell clock is never covered by the plate chip.
    label_bottom = sv.LabelAnnotator(text_position=sv.Position.BOTTOM_LEFT, **label_style)

    total = int(ev["vlm_called"].sum())
    saved = 0
    last_det: dict | None = None

    def process(video_ts: float, frame: np.ndarray) -> np.ndarray:
        nonlocal last_det, saved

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

        det = None
        in_zone = None
        label_below = False
        if shown is not None:
            b = (shown["box_y0"], shown["box_x0"], shown["box_y1"], shown["box_x1"])
            x0 = max(0, min(width - 1, int(b[1] / 1000 * width)))
            y0 = max(0, min(height - 1, int(b[0] / 1000 * height)))
            x1 = max(0, min(width - 1, int(b[3] / 1000 * width)))
            y1 = max(0, min(height - 1, int(b[2] / 1000 * height)))
            if x1 > x0 and y1 > y0:
                conf = shown["confidence"]
                conf = float(conf) if isinstance(conf, (int, float)) else 1.0
                det = sv.Detections(
                    xyxy=np.array([[x0, y0, x1, y1]], dtype=np.float32),
                    confidence=np.array([conf], dtype=np.float32),
                    class_id=np.array([0], dtype=int),
                )
                if zone is not None:
                    in_zone = bool(zone.trigger(det)[0])
                label_below = y0 < 180

        if zone_annotator is not None:
            frame = zone_annotator.annotate(frame, label=zone_name)

        # HUD first, so the detection overlay always sits on top of it.
        lines = [
            ("OPS AUDITOR", CYAN),
            (
                f"T+{_clock(video_ts)}   GATE: {'MOVING' if moving_now else 'STATIC'}",
                WHITE if moving_now else (150, 150, 150),
            ),
            (f"VLM CALLS: {total}", (200, 200, 200)),
        ]
        if zone is not None and det is not None:
            lines.append(
                (f"ZONE: {'IN' if in_zone else 'OUT'}", AMBER if in_zone else (150, 150, 150))
            )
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

        if det is not None:
            plate = str(shown["plate_text"] or "").strip().upper() or "UNREAD PLATE"
            label = f"{plate}  {det.confidence[0]:.0%}"
            frame = box_annotator.annotate(frame, det)
            annotator = label_bottom if label_below else label_top
            frame = annotator.annotate(frame, det, labels=[label])

        if frames_dir and moving_now and saved < 40:
            cv2.imwrite(str(frames_dir / f"frame_{saved:03d}.png"), frame)
            saved += 1

        return frame

    try:
        writer.write(process(first_ts, first_frame))
        for video_ts, frame in frames:
            writer.write(process(video_ts, frame))
    finally:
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

    source = ingest.open_source(args.source, interval=args.snapshot_interval)
    if args.mode != "auto" and args.mode != source.mode:
        source.close()
        sys.exit(
            f"--mode {args.mode} was requested, but {args.source!r} resolves to a "
            f"{source.mode} source. Refusing to mislabel it."
        )

    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)
    if source.mode == "live" and args.annotate and not args.save_frames:
        source.close()
        sys.exit(
            "live runs need --save-frames: the stream cannot be re-read, so the "
            "annotated video is built from the frames the auditor actually saw."
        )

    gate = MotionGate(threshold=args.gate_threshold)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    sampled = gated = calls = 0
    last_call_ts = -1e9
    first_sample = True
    started = time.time()

    print(f"source: {source.mode.upper()} -- {source.detail}", flush=True)

    try:
        for video_ts, frame in iter_frames(source, args.gate_fps, args.duration):
            sampled += 1

            # Keep the pixels the auditor actually saw. For a live source this
            # is the only way to render an overlay afterwards.
            if args.save_frames:
                cv2.imwrite(
                    str(args.save_frames / f"{video_ts:012.6f}.jpg"),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                )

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
        source.close()
        conn.commit()

    elapsed = time.time() - started
    print(
        f"\nrun {run_id}: sampled={sampled} motion_gated={gated} "
        f"vlm_calls={calls} elapsed={elapsed:.1f}s"
    )
    if sampled:
        print(f"gate skipped {100 * (sampled - gated) / sampled:.0f}% of sampled frames")
    print(f"db: {db_path.resolve()}")

    meta = {
        "run_id": run_id,
        "mode": source.mode,
        "source": args.source,
        "description": source.description,
        "detail": source.detail,
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sampled": sampled,
        "gated": gated,
        "calls": calls,
        "gate_threshold": args.gate_threshold,
        "cadence": args.cadence,
        "duration": args.duration,
        "annotated": args.annotate or None,
        "frames": str(args.save_frames) if args.save_frames else None,
        "keyframes": str(args.frames_dir) if args.frames_dir else None,
        "zone": str(args.zone) if args.zone else None,
    }
    (db_path.parent / "last_run.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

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
            frames_from=Path(args.save_frames) if args.save_frames else None,
            zone_path=Path(args.zone) if args.zone else None,
        )

    conn.close()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Motion-gated vision auditor")
    p.add_argument(
        "--source",
        required=True,
        help="video file, camera index, rtsp/http(s) stream, YouTube live URL, or JPEG snapshot URL",
    )
    p.add_argument(
        "--mode",
        choices=["auto", "live", "replay"],
        default="auto",
        help="assert the source kind; refuses to run if it disagrees with what was opened",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="stop after N seconds of footage (live sources never end on their own)",
    )
    p.add_argument(
        "--snapshot-interval",
        type=float,
        default=2.0,
        help="seconds between polls of a still-image camera",
    )
    p.add_argument(
        "--save-frames",
        type=Path,
        default=None,
        help="write every sampled frame as JPEG, so a live run can be re-rendered",
    )
    p.add_argument(
        "--zone",
        type=Path,
        default=None,
        help='JSON polygon {"name": "...", "polygon": [[x,y],...]} normalised 0-1',
    )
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
