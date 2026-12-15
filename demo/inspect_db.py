"""Print the detections in the audit database in a readable form."""
import argparse
import sqlite3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/auditor.db")
    a = ap.parse_args()

    conn = sqlite3.connect(a.db)
    conn.row_factory = sqlite3.Row

    rows = list(
        conn.execute(
            "SELECT video_ts, vehicle_present, vehicle_type, plate_text, confidence,"
            " scene, box_y0, box_x0, box_y1, box_x1, error FROM events"
            " WHERE vlm_called = 1 ORDER BY video_ts"
        )
    )
    if not rows:
        print("no VLM calls recorded")
        return

    for r in rows:
        d = dict(r)
        if d["error"]:
            print(f"t={d['video_ts']:6.1f}  ERROR {d['error'][:120]}")
            continue
        box = (d["box_y0"], d["box_x0"], d["box_y1"], d["box_x1"])
        box_s = (
            f"({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f})"
            if None not in box
            else "none"
        )
        print(
            f"t={d['video_ts']:6.1f}  present={d['vehicle_present']}  "
            f"type={str(d['vehicle_type']):10}  plate={str(d['plate_text'])!r:16}  "
            f"conf={d['confidence']}  box={box_s}"
        )
        if d["scene"]:
            print(f"          scene: {d['scene'][:100]}")

    totals = conn.execute(
        "SELECT COUNT(*), SUM(gated), SUM(vlm_called) FROM events"
    ).fetchone()
    print(f"\nsampled={totals[0]}  gated={totals[1]}  calls={totals[2]}")
    conn.close()


if __name__ == "__main__":
    main()
