"""Re-render the annotated video from an existing run, without paying for API calls."""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auditor import render_annotation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="data/auditor.db")
ap.add_argument("--source", default="out/yard_real.mp4")
ap.add_argument("--out", default="out/annotated.mp4")
ap.add_argument("--frames-dir", default="out/frames")
ap.add_argument("--frames-from", default="", help="replay captured JPEGs instead of the source")
ap.add_argument("--zone", default="", help="JSON polygon for supervision zone logic")
ap.add_argument("--gate-fps", type=float, default=2.0)
ap.add_argument("--box-hold", type=float, default=3.0)
a = ap.parse_args()

conn = sqlite3.connect(a.db)
row = conn.execute(
    "SELECT run_id FROM events GROUP BY run_id ORDER BY MAX(video_ts) DESC LIMIT 1"
).fetchone()
if not row:
    sys.exit("no runs in the database")

run_id = row[0]
print("re-rendering run", run_id)
render_annotation(
    a.source,
    conn,
    run_id,
    Path(a.out),
    a.gate_fps,
    a.box_hold,
    Path(a.frames_dir) if a.frames_dir else None,
    frames_from=Path(a.frames_from) if a.frames_from else None,
    zone_path=Path(a.zone) if a.zone else None,
)
conn.close()
