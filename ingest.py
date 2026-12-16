"""Frame sources: recorded footage, live streams, and live snapshot cameras.

All three are real. There is no synthetic fallback here: if a source cannot be
opened, this module raises, and the run stops. That is deliberate -- a demo that
quietly invents frames is worse than one that fails loudly.

    replay    a local video file, timestamped by video position
    stream    RTSP / RTMP / HLS / HTTP video, or a YouTube live URL (vidgear
              CamGear, which uses yt-dlp for the YouTube extraction)
    snapshot  a public still-image camera, polled on an interval (Caltrans
              highway cameras publish a JPEG that updates every few seconds)

The distinction matters to the auditor: replay can be re-read for annotation,
a live source cannot, so live runs save the frames they actually saw.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import requests

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
STREAM_PREFIXES = ("rtsp://", "rtmp://", "udp://", "http://", "https://")
YOUTUBE_MARKERS = ("youtube.com/", "youtu.be/")

USER_AGENT = "ops-auditor/1.0 (+https://github.com/sihlangu-mthembu/ops-auditor)"


class Source:
    """A stream of (seconds, frame). `mode` is what the UI labels the feed."""

    mode: str = "replay"
    description: str = ""
    detail: str = ""

    def frames(self, sample_fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FileSource(Source):
    mode = "replay"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.description = self.path.name
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise SystemExit(f"Could not open video file: {self.path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.detail = f"{self.path} ({self.fps:.0f} fps)"

    def frames(self, sample_fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
        # grab() decodes without colour conversion, so skipped frames are cheap.
        step = max(1, int(round(self.fps / max(sample_fps, 0.01))))
        idx = 0
        while True:
            if not self._cap.grab():
                break
            if idx % step == 0:
                ok, frame = self._cap.retrieve()
                if not ok:
                    break
                yield idx / self.fps, frame
            idx += 1

    def close(self) -> None:
        self._cap.release()


class StreamSource(Source):
    mode = "live"

    def __init__(self, url: str) -> None:
        from vidgear.gears import CamGear

        self.url = url
        self.description = url
        options: dict[str, object] = {}
        if _is_youtube(url):
            # YouTube live is the one case where a resolution cap matters: the
            # stream can be 4K, and the VLM does not need it.
            options = {"STREAM_RESOLUTION": "480p"}
        self._stream = CamGear(
            source=url, stream_mode=True, logging=False, **options
        ).start()
        self._started = time.monotonic()
        self.detail = f"{url} (CamGear live)"

    def frames(self, sample_fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
        interval = 1.0 / max(sample_fps, 0.01)
        last = -1e9
        while True:
            frame = self._stream.read()
            if frame is None:
                break
            ts = time.monotonic() - self._started
            if ts - last >= interval:
                last = ts
                yield ts, frame

    def close(self) -> None:
        self._stream.stop()


class SnapshotSource(Source):
    """A still-image camera that republishes its JPEG every few seconds."""

    mode = "live"

    def __init__(self, url: str, interval: float = 2.0) -> None:
        self.url = url
        self.interval = max(0.5, interval)
        self.description = url
        self.detail = f"{url} (JPEG snapshot every {self.interval:g}s)"
        self._started = time.monotonic()
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT

    def frames(self, sample_fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
        failures = 0
        while True:
            try:
                response = self._session.get(self.url, timeout=15)
                response.raise_for_status()
                frame = cv2.imdecode(
                    np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    raise ValueError("response was not a decodable image")
                failures = 0
            except Exception as exc:  # transient camera or network fault
                failures += 1
                print(f"  snapshot fetch failed ({failures}): {exc}", flush=True)
                if failures >= 5:
                    print("  giving up after five consecutive failures", flush=True)
                    break
                time.sleep(self.interval)
                continue

            yield time.monotonic() - self._started, frame
            time.sleep(self.interval)


class WebcamSource(Source):
    mode = "live"

    def __init__(self, index: int) -> None:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise SystemExit(f"Could not open camera index {index}")
        self.description = f"camera {index}"
        self.detail = f"local camera index {index}"
        self._started = time.monotonic()

    def frames(self, sample_fps: float = 2.0) -> Iterator[tuple[float, np.ndarray]]:
        interval = 1.0 / max(sample_fps, 0.01)
        last = -1e9
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            ts = time.monotonic() - self._started
            if ts - last >= interval:
                last = ts
                yield ts, frame

    def close(self) -> None:
        self._cap.release()


def _is_youtube(url: str) -> bool:
    low = url.lower()
    return any(marker in low for marker in YOUTUBE_MARKERS)


def is_snapshot(url: str) -> bool:
    """Best-effort: is this URL a still image rather than a video stream?"""
    path = url.split("?")[0].lower()
    if path.endswith(IMAGE_SUFFIXES):
        return True
    try:
        head = requests.head(url, timeout=10, allow_redirects=True)
        content_type = head.headers.get("content-type", "").lower()
        if content_type.startswith("image/"):
            return True
        if content_type:
            return False
    except requests.RequestException:
        pass
    return False


def open_source(target: str, interval: float = 2.0) -> Source:
    """Open a file, a live stream, or a snapshot camera. Never a mock."""
    text = target.strip()
    if not text:
        raise SystemExit("empty source")

    if text.isdigit():
        return WebcamSource(int(text))

    path = Path(text)
    if path.exists():
        return FileSource(path)

    low = text.lower()
    if _is_youtube(low) or low.startswith(("rtsp://", "rtmp://", "udp://")):
        return StreamSource(text)

    if low.startswith(("http://", "https://")):
        return SnapshotSource(text, interval) if is_snapshot(text) else StreamSource(text)

    raise SystemExit(
        f"Could not resolve source {target!r}. Use a file path, a camera index, "
        "an rtsp/http(s) stream, a YouTube live URL, or an image URL."
    )
