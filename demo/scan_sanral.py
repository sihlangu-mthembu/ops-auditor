"""Scan the SANRAL i-TRAFFIC camera list and build a thumbnail sheet.

The list API returns every camera with a stable id; the image endpoint
/map/Cctv/<id> returns a JPEG that refreshes on the camera's own interval.
This samples them and keeps the ones that actually show a road.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import requests

BASE = "https://www.i-traffic.co.za"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": f"{BASE}/cctv"}


def main() -> None:
    payload = {
        "draw": 1,
        "start": 0,
        "length": 2000,
        "search": {"value": "", "regex": False},
        "order": [],
    }
    response = requests.post(
        f"{BASE}/List/GetData/Cameras",
        json=payload,
        headers={**HEADERS, "Content-Type": "application/json", "X-Requested-With": "XMLHttpRequest"},
        timeout=60,
    )
    response.raise_for_status()
    cameras = response.json()["data"]
    print(f"cameras listed: {len(cameras)}")

    # Prefer the busiest provinces and avoid duplicates by description.
    wanted = {"Gauteng", "Western Cape", "KwaZulu-Natal"}
    pool = [c for c in cameras if c.get("region") in wanted and c.get("displayCamera")]
    print(f"in target provinces: {len(pool)}")

    thumbs = []
    picked = []
    step = max(1, len(pool) // 60)
    for cam in pool[::step]:
        if len(thumbs) >= 24:
            break
        url = f"{BASE}/map/Cctv/{cam['DT_RowId']}"
        try:
            blob = requests.get(url, headers=HEADERS, timeout=15).content
            frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if grey.mean() < 30 or grey.std() < 20:
                continue
            thumb = cv2.resize(frame, (320, 180))
            label = f"{cam['roadway']} {cam['description1']}"[:44]
            cv2.putText(thumb, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                thumb,
                cam["region"],
                (5, 174),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            thumbs.append(thumb)
            picked.append(
                {
                    "id": cam["DT_RowId"],
                    "name": cam["description1"],
                    "roadway": cam["roadway"],
                    "region": cam["region"],
                    "refresh_s": cam.get("refreshRateMs", 0) / 1000,
                    "url": url,
                }
            )
        except Exception:
            continue

    if not thumbs:
        raise SystemExit("no usable camera images")

    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 180, cols * 320, 3), 20, np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * 180 : (r + 1) * 180, c * 320 : (c + 1) * 320] = thumb

    Path("out").mkdir(exist_ok=True)
    cv2.imwrite("out/sanral_candidates.jpg", sheet)
    Path("out/sanral_candidates.json").write_text(json.dumps(picked, indent=2), encoding="utf-8")
    print(f"sheet: out/sanral_candidates.jpg  ({len(picked)} cameras)")
    print(json.dumps(picked[:5], indent=2))


if __name__ == "__main__":
    main()
