"""Find a usable public live road camera from the CamStreamer traffic gallery.

Downloads the gallery metadata, keeps streams whose titles suggest a road, and
builds a thumbnail sheet so a human can pick one with daylight and actual
traffic instead of a car park or a night shot.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import requests

GALLERY = "https://camstreamer.com/live/category-view?gallery_video_category_id=14"
WORDS = (
    "road",
    "traffic",
    "highway",
    "street",
    "intersection",
    "bridge",
    "avenue",
    "blvd",
    "boulevard",
    "crossing",
    "motorway",
    "junction",
    "roundabout",
)


def main() -> None:
    html = requests.get(GALLERY, timeout=40, headers={"User-Agent": "Mozilla/5.0"}).text
    # The gallery embeds JSON with escaped quotes; normalise before matching.
    html = html.replace('\\"', '"')
    pattern = re.compile(
        r'"imgSrc":"https://i\.ytimg\.com/vi/([A-Za-z0-9_-]{11})/mqdefault_live\.jpg"'
        r',"id":\d+,"name":"([^"]+)"'
    )
    entries = [
        {"id": m.group(1), "name": m.group(2)}
        for m in pattern.finditer(html)
        if any(word in m.group(2).lower() for word in WORDS)
    ]
    print(f"gallery entries: {len(entries)}")

    thumbs, picked = [], []
    for entry in entries[:40]:
        try:
            blob = requests.get(
                f"https://i.ytimg.com/vi/{entry['id']}/mqdefault_live.jpg", timeout=15
            ).content
            img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (320, 180))
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Reject flat or nearly black frames before a human even looks.
            if grey.std() < 12 or grey.mean() < 25:
                continue
            label = entry["name"][:42]
            cv2.putText(img, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            thumbs.append(img)
            picked.append(entry)
            if len(thumbs) >= 24:
                break
        except Exception:
            continue

    if not thumbs:
        raise SystemExit("no usable thumbnails")

    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 180, cols * 320, 3), 20, np.uint8)
    for i, img in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * 180 : (r + 1) * 180, c * 320 : (c + 1) * 320] = img

    Path("out").mkdir(exist_ok=True)
    cv2.imwrite("out/stream_candidates.jpg", sheet)
    Path("out/stream_candidates.txt").write_text(
        "\n".join(f"{e['name']}\thttps://www.youtube.com/watch?v={e['id']}" for e in picked),
        encoding="utf-8",
    )
    print(f"sheet: out/stream_candidates.jpg  ({len(picked)} candidates)")
    print("mapping: out/stream_candidates.txt")


if __name__ == "__main__":
    main()
