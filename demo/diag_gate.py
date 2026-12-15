"""Diagnostic: what motion scores does the demo clip actually produce?"""
import cv2
import numpy as np

SRC = "out/demo_yard.mp4"

cap = cv2.VideoCapture(SRC)
fps = cap.get(cv2.CAP_PROP_FPS)
print("fps:", fps, "frames:", cap.get(cv2.CAP_PROP_FRAME_COUNT))

step = 5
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
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if prev is not None:
            scores.append((idx / fps, float(cv2.absdiff(prev, grey).mean())))
        prev = grey
    idx += 1
cap.release()

if scores:
    values = [s for _, s in scores]
    print(f"samples: {len(scores)}")
    print(f"min {min(values):.2f}  max {max(values):.2f}  mean {np.mean(values):.2f}")
    top = sorted(scores, key=lambda x: -x[1])[:8]
    print("top scores:")
    for t, s in top:
        print(f"  t={t:6.1f}s  score={s:6.2f}")
    mobile = [t for t, s in scores if s >= 2.5]
    print(f"frames >= 2.5: {len(mobile)}  (first {mobile[0] if mobile else None})")
