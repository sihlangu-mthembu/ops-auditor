"""Make an annotated MP4 that a browser can actually play.

OpenCV writes MPEG-4 Part 2 (`mp4v`) because its bundled FFmpeg build often has
no H.264 encoder. Chrome and Firefox refuse that codec, so the dashboard shows
an unplayable black box. This transcodes to H.264 with a static FFmpeg from
imageio-ffmpeg and writes `<name>_web.mp4` next to the original.

    python demo/webify.py out/annotated_live.mp4
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg


def is_browser_codec(path: Path) -> bool:
    """H.264 in MP4 is playable; mp4v and friends are not."""
    cap = cv2.VideoCapture(str(path))
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()
    tag = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip()
    return tag in {"avc1", "h264", "H264"}


def webify(source: Path, target: Path | None = None, crf: int = 23) -> Path:
    """Transcode an OpenCV mp4v video to browser-playable H.264."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"no such video: {source}")
    target = Path(target) if target else source.with_name(f"{source.stem}_web.mp4")

    if is_browser_codec(source):
        return source

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-i", str(source),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-movflags", "+faststart",
        str(target),
    ]
    subprocess.run(command, check=True)
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="", help="default: <stem>_web.mp4")
    ap.add_argument("--crf", type=int, default=23)
    a = ap.parse_args()

    source = Path(a.video)
    if not source.exists():
        raise SystemExit(f"no such video: {source}")
    target = Path(a.out) if a.out else source.with_name(f"{source.stem}_web.mp4")

    if is_browser_codec(source):
        print(f"already browser-playable: {source}")
        return

    out = webify(source, target, crf=a.crf)
    cap = cv2.VideoCapture(str(out))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"web video: {out}  ({frames} frames, {fps:.2f} fps, {out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
