"""Scan public traffic cameras and rank them by usable contrast.

Night feeds are often either black or blown out by headlights, and both waste
VLM calls. This fetches the still images, measures contrast, and writes a sheet
of the best candidates so a human can pick one.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

DISTRICTS = ["d3", "d4"]


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    rows = []
    for district in DISTRICTS:
        url = (
            f"https://cwwp2.dot.ca.gov/data/{district}/cctv/"
            f"cctvStatusD{district[1:].zfill(2)}.json"
        )
        try:
            data = requests.get(url, timeout=30).json()["data"]
        except Exception as exc:
            print(f"skip {district}: {exc}")
            continue
        for item in data[:limit]:
            cam = item["cctv"]
            if str(cam.get("inService", "")).lower() != "true":
                continue
            meta = cam["imageData"]["static"]
            img_url = meta["currentImageURL"]
            try:
                blob = requests.get(img_url, timeout=15).content
                frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rows.append(
                    {
                        "std": float(grey.std()),
                        "mean": float(grey.mean()),
                        "shape": frame.shape,
                        "name": cam["location"]["locationName"],
                        "url": img_url,
                        "hls": cam["imageData"].get("streamingVideoURL", ""),
                        "frame": frame,
                    }
                )
            except Exception:
                continue

    rows.sort(key=lambda r: -r["std"])
    print(f"scanned {len(rows)} cameras")
    for row in rows[:10]:
        print(
            f"  std={row['std']:6.1f} mean={row['mean']:6.1f} "
            f"{row['shape'][1]}x{row['shape'][0]}  {row['name']}"
        )
        print(f"     still: {row['url']}")
        if row["hls"]:
            print(f"     hls:   {row['hls']}")

    thumbs = []
    for row in rows[:6]:
        thumb = cv2.resize(row["frame"], (426, 240))
        cv2.putText(
            thumb,
            row["name"][:40],
            (6, 228),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        thumbs.append(thumb)
    if len(thumbs) == 6:
        sheet = np.vstack([np.hstack(thumbs[i : i + 2]) for i in range(0, 6, 2)])
        Path("out").mkdir(exist_ok=True)
        cv2.imwrite("out/caltrans_candidates.jpg", sheet)
        print("sheet: out/caltrans_candidates.jpg")

    Path("out/caltrans_candidates.txt").write_text(
        "\n".join(f"{r['name']}\t{r['url']}\t{r['hls']}" for r in rows[:10]),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
