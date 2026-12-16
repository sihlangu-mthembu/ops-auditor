"""Probe a live source: what actually arrives, and how fast does it change?

    python demo/probe_live.py --source <url> --seconds 20

Prints one line per delivered frame with a content hash. If the hash never
changes, the camera is not updating -- useful to know before blaming the gate.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--out", default="out/live_probe")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    source = ingest.open_source(a.source, interval=a.interval)
    print(f"mode={source.mode}  {source.detail}")

    seen = {}
    prev = None
    try:
        for ts, frame in source.frames(2.0):
            digest = hashlib.md5(frame.tobytes()).hexdigest()[:10]
            seen.setdefault(digest, []).append(ts)

            small = cv2.resize(frame, (320, max(1, int(frame.shape[0] * 320 / frame.shape[1]))))
            grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            score = 0.0 if prev is None else float(cv2.absdiff(prev, grey).mean())
            prev = grey

            path = out / f"{ts:08.2f}.jpg"
            cv2.imwrite(str(path), frame)
            print(
                f"  t={ts:7.2f}s  {frame.shape[1]}x{frame.shape[0]}  "
                f"motion={score:5.2f}  hash={digest}  {path.name}"
            )
            if ts >= a.seconds:
                break
    finally:
        source.close()

    print(f"\nframes={sum(len(v) for v in seen.values())}  distinct={len(seen)}")
    for digest, stamps in seen.items():
        print(f"  {digest}: {len(stamps)} frame(s), first {stamps[0]:.1f}s, last {stamps[-1]:.1f}s")


if __name__ == "__main__":
    main()
