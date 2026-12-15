"""Diagnostic: what motion scores does a clip actually produce?

Run this first on any new camera or clip. It tells you what gate threshold that
particular scene needs, instead of guessing and either missing trucks or
paying for empty concrete.
"""
import argparse

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="out/demo_yard.mp4")
    ap.add_argument("--gate-fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=320)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    step = max(1, int(round(fps / a.gate_fps)))
    print(f"source: {a.source}")
    print(f"fps: {fps}  frames: {frames}  duration: {frames / fps:.1f}s  step: {step}")

    idx = 0
    prev = None
    scores = []
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            small = cv2.resize(
                frame, (a.width, max(1, int(h * a.width / w))), interpolation=cv2.INTER_AREA
            )
            grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if prev is not None:
                scores.append((idx / fps, float(cv2.absdiff(prev, grey).mean())))
            prev = grey
        idx += 1
    cap.release()

    if not scores:
        raise SystemExit("no samples")

    values = [s for _, s in scores]
    print(f"samples: {len(scores)}")
    print(f"min {min(values):.2f}  max {max(values):.2f}  mean {np.mean(values):.2f}")
    print("top scores:")
    for t, s in sorted(scores, key=lambda x: -x[1])[:8]:
        print(f"  t={t:6.2f}s  score={s:6.2f}")
    for threshold in (1.5, 2.5, 4.0, 6.0):
        hits = [t for t, s in scores if s >= threshold]
        pct = 100 * len(hits) / len(scores)
        print(f"  >= {threshold:<4}: {len(hits):4} frames ({pct:4.0f}%)")


if __name__ == "__main__":
    main()
