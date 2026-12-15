"""Extract stills from the annotated video and compose a contact sheet."""
import argparse
from pathlib import Path

import cv2
import numpy as np

TIMES = [0.5, 3.5, 7.5, 9.5]


def grab(video: str, t: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="out/annotated.mp4")
    ap.add_argument("--out", default="out/contact_sheet.png")
    ap.add_argument("--stills", default="out/stills")
    ap.add_argument("--max-width", type=int, default=0, help="downscale the sheet to this width")
    a = ap.parse_args()

    Path(a.stills).mkdir(parents=True, exist_ok=True)
    frames = []
    for t in TIMES:
        f = grab(a.video, t)
        if f is None:
            continue
        cv2.imwrite(str(Path(a.stills) / f"t{int(t):03d}.png"), f)
        frames.append((t, f))

    if not frames:
        raise SystemExit("no frames extracted")

    h, w = frames[0][1].shape[:2]
    cols, rows = 2, (len(frames) + 1) // 2
    sheet = np.full((rows * h + (rows + 1) * 8, cols * w + (cols + 1) * 8, 3), 24, np.uint8)

    for i, (t, f) in enumerate(frames):
        r, c = divmod(i, cols)
        y = 8 + r * (h + 8)
        x = 8 + c * (w + 8)
        sheet[y:y + h, x:x + w] = f

    if a.max_width and sheet.shape[1] > a.max_width:
        scale = a.max_width / sheet.shape[1]
        sheet = cv2.resize(
            sheet,
            (a.max_width, int(sheet.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )

    cv2.imwrite(a.out, sheet)
    print(f"contact sheet: {a.out}  ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
