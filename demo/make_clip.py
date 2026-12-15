#!/usr/bin/env python3
"""Generate a synthetic yard clip so the pipeline can be run without real footage.

60 seconds at 10 fps, following the rhythm of a real yard:

    0-10s   empty yard            -> gate stays quiet
    10-16s  truck drives in       -> hard motion, gate fires
    16-40s  truck parked          -> truck is present, gate is silent
    40-46s  truck drives out      -> hard motion, gate fires
    46-60s  empty yard            -> gate stays quiet

That middle stretch is the point: a vehicle is in shot for 30 seconds, but only
about 12 of them contain motion. A gate tuned on "is something else happening"
is the difference between a handful of API calls and hundreds.

    python demo/make_clip.py out/demo_yard.mp4
    python auditor.py --source out/demo_yard.mp4 --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 360, 10

TRUCK_W, TRUCK_H = 200, 90
PARK_X = (W - TRUCK_W) // 2
PARK_Y = H - 150


def truck_x(t: float) -> int | None:
    """Where the truck is at time t (seconds), or None when it is off-set."""
    if 10.0 <= t < 16.0:  # driving in, left edge to centre
        f = (t - 10.0) / 6.0
        return int(-TRUCK_W + f * (PARK_X + TRUCK_W))
    if 16.0 <= t < 40.0:  # parked
        return PARK_X
    if 40.0 <= t < 46.0:  # driving out, centre to right edge
        f = (t - 40.0) / 6.0
        return int(PARK_X + f * (W - PARK_X))
    return None


def draw_truck(frame: np.ndarray, x: int, y: int) -> None:
    cv2.rectangle(frame, (x, y), (x + TRUCK_W, y + TRUCK_H), (35, 55, 150), -1)
    cv2.rectangle(
        frame, (x + TRUCK_W - 45, y - 40), (x + TRUCK_W - 5, y), (45, 70, 175), -1
    )
    for wx in (x + 40, x + TRUCK_W - 45):
        cv2.circle(frame, (wx, y + TRUCK_H), 16, (18, 18, 18), -1)
    # a legible plate, so a VLM has something real to read
    cv2.rectangle(frame, (x + 62, y + 52), (x + 178, y + 82), (238, 238, 238), -1)
    cv2.putText(
        frame, "CA 421 887", (x + 68, y + 76), cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (25, 25, 25), 1, cv2.LINE_AA,
    )


def build(path: Path, seconds: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        sys.exit("could not open the video writer (is mp4v available?)")

    total = seconds * FPS
    for i in range(total):
        t = i / FPS
        frame = np.full((H, W, 3), 70, dtype=np.uint8)

        # static yard furniture: gate posts and a painted line
        cv2.rectangle(frame, (24, 24), (56, H - 24), (95, 95, 95), -1)
        cv2.line(frame, (0, H - 56), (W, H - 56), (205, 205, 205), 3)
        cv2.putText(
            frame, "BAY 4", (W - 140, 46), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (140, 140, 140), 2,
        )

        x = truck_x(t)
        if x is not None:
            draw_truck(frame, x, PARK_Y)

        writer.write(frame)

    writer.release()
    print(f"wrote {path} ({seconds}s @ {FPS}fps, {total} frames)")


def main() -> int:
    p = argparse.ArgumentParser(description="Generate a synthetic yard clip")
    p.add_argument("path", nargs="?", default="out/demo_yard.mp4")
    p.add_argument("--seconds", type=int, default=60)
    a = p.parse_args()
    build(Path(a.path), a.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
