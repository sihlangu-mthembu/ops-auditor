"""Unit and keyless end-to-end tests for ops-auditor.

Covers:
  * MotionGate scoring, auto-threshold calibration, and night/low-contrast guard
  * SimpleIoUTracker persistence and aging
  * episodes.build_episodes() gap splitting, dwell/idle math, UNREAD preservation
  * Reconciliation UNREAD semantics (unconfirmed vs billed over vs matches)
  * Ingest provenance enforcement (no synthetic fallback, refuses --mode mismatch)
  * Keyless --dry-run end-to-end CLI execution + annotation with PolygonZone & LineZone
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import auditor  # noqa: E402
import episodes  # noqa: E402
import ingest  # noqa: E402
from app import reconcile_df, sighting_table  # noqa: E402


def _make_frame(luma: int = 120, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Create a synthetic BGR test frame with optional bright rectangle."""
    frame = np.full((180, 320, 3), luma, dtype=np.uint8)
    # Add subtle texture so contrast is non-zero on normal frames
    if luma >= 40:
        frame[::4, ::4] = min(255, luma + 40)
    if box is not None:
        x0, y0, x1, y1 = box
        cv2.rectangle(frame, (x0, y0), (x1, y1), (240, 240, 240), -1)
    return frame


class TestMotionGateAndGuards(unittest.TestCase):
    def test_static_frames_do_not_trip_moving_frame_trips(self) -> None:
        gate = auditor.MotionGate(threshold=2.5)
        f1 = _make_frame(120)
        f2 = _make_frame(120)
        f3 = _make_frame(120, box=(40, 40, 200, 140))

        tripped1, score1 = gate.tripped(f1)
        tripped2, score2 = gate.tripped(f2)
        tripped3, score3 = gate.tripped(f3)

        self.assertFalse(tripped1)
        self.assertEqual(score1, 0.0)
        self.assertFalse(tripped2)
        self.assertEqual(score2, 0.0)
        self.assertTrue(tripped3)
        self.assertGreater(score3, 2.5)

    def test_calibrate_threshold_resists_single_spike(self) -> None:
        # 7 quiet frames around 1.0 + 1 huge truck spike at 22.0
        scores = [0.9, 1.0, 1.1, 1.0, 0.95, 1.05, 1.0, 22.0]
        thresh = auditor.calibrate_threshold(scores)
        self.assertGreaterEqual(thresh, 1.5)
        self.assertLess(thresh, 4.0)

    def test_frame_quality_rejects_dark_and_flat_frames(self) -> None:
        dark = np.full((180, 320, 3), 10, dtype=np.uint8)
        flat = np.full((180, 320, 3), 128, dtype=np.uint8)
        good = _make_frame(120, box=(20, 20, 140, 120))

        ok_dark, luma_dark, _ = auditor.frame_quality(dark, min_brightness=28.0, min_contrast=14.0)
        ok_flat, _, std_flat = auditor.frame_quality(flat, min_brightness=28.0, min_contrast=14.0)
        ok_good, _, _ = auditor.frame_quality(good, min_brightness=28.0, min_contrast=14.0)

        self.assertFalse(ok_dark)
        self.assertLess(luma_dark, 28.0)
        self.assertFalse(ok_flat)
        self.assertLess(std_flat, 14.0)
        self.assertTrue(ok_good)


class TestSimpleIoUTracker(unittest.TestCase):
    def test_tracker_keeps_id_on_overlap_and_assigns_new_id_when_far(self) -> None:
        tracker = auditor.SimpleIoUTracker(iou_threshold=0.25, max_age=3)
        d1 = sv.Detections(xyxy=np.array([[10, 10, 100, 100]], dtype=np.float32))
        d2 = sv.Detections(xyxy=np.array([[15, 12, 105, 102]], dtype=np.float32))
        d3 = sv.Detections(xyxy=np.array([[220, 10, 300, 100]], dtype=np.float32))

        t1 = tracker.update(d1)
        t2 = tracker.update(d2)
        t3 = tracker.update(d3)

        self.assertEqual(int(t1.tracker_id[0]), 1)
        self.assertEqual(int(t2.tracker_id[0]), 1)
        self.assertEqual(int(t3.tracker_id[0]), 2)


class TestEpisodes(unittest.TestCase):
    def test_empty_events(self) -> None:
        self.assertEqual(episodes.build_episodes(pd.DataFrame()), [])

    def test_gap_splitting_and_unread_preservation(self) -> None:
        df = pd.DataFrame(
            [
                {"video_ts": 0.0, "gated": 1, "vehicle_present": 1, "plate_text": "", "confidence": 0.9},
                {"video_ts": 5.0, "gated": 0, "vehicle_present": 0, "plate_text": "", "confidence": None},
                {"video_ts": 10.0, "gated": 1, "vehicle_present": 1, "plate_text": "", "confidence": 0.95},
                {"video_ts": 90.0, "gated": 1, "vehicle_present": 1, "plate_text": "CA123", "confidence": 0.88},
            ]
        )
        eps = episodes.build_episodes(df, gap_s=60.0)
        self.assertEqual(len(eps), 2)
        self.assertEqual(eps[0]["plate"], "UNREAD")
        self.assertEqual(eps[0]["dwell_s"], 10.0)
        self.assertEqual(eps[0]["detections"], 2)
        self.assertEqual(eps[1]["plate"], "CA123")
        self.assertIsNotNone(episodes.episode_at(eps, 5.0))
        self.assertIsNone(episodes.episode_at(eps, 50.0))


class TestReconciliation(unittest.TestCase):
    def _invoice(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"plate": "ND100", "trip_id": "T1", "amount_zar": 1000},
                {"plate": "ND100", "trip_id": "T2", "amount_zar": 1000},
            ]
        )

    def test_shortfall_with_unread_is_unconfirmed_not_billed_over(self) -> None:
        events = pd.DataFrame(
            [
                {"video_ts": 1.0, "vehicle_present": 1, "plate_text": "", "confidence": 0.9},
            ]
        )
        obs = sighting_table(events)
        table = reconcile_df(obs, self._invoice())
        self.assertEqual(table.loc["ND100", "verdict"], "unconfirmed")

    def test_shortfall_without_unread_is_billed_over(self) -> None:
        events = pd.DataFrame(
            [
                {"video_ts": 1.0, "vehicle_present": 1, "plate_text": "ND100", "confidence": 0.9},
            ]
        )
        obs = sighting_table(events)
        table = reconcile_df(obs, self._invoice())
        self.assertEqual(table.loc["ND100", "verdict"], "billed over")

    def test_exact_match_after_cooldown(self) -> None:
        events = pd.DataFrame(
            [
                {"video_ts": 1.0, "vehicle_present": 1, "plate_text": "ND100", "confidence": 0.9},
                {"video_ts": 50.0, "vehicle_present": 1, "plate_text": "ND100", "confidence": 0.9},
                {"video_ts": 400.0, "vehicle_present": 1, "plate_text": "ND100", "confidence": 0.9},
            ]
        )
        obs = sighting_table(events, cooldown_s=300.0)
        self.assertEqual(len(obs), 2)
        table = reconcile_df(obs, self._invoice())
        self.assertEqual(table.loc["ND100", "verdict"], "matches")


class TestProvenanceAndDryRun(unittest.TestCase):
    def test_open_source_refuses_unknown_input(self) -> None:
        with self.assertRaises(SystemExit):
            ingest.open_source("definitely_not_a_real_file_or_url.xyz")

    def test_dry_run_end_to_end_and_mode_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip = tmp_dir / "clip.mp4"
            db_path = tmp_dir / "test.db"
            out_vid = tmp_dir / "annotated.mp4"
            zone_file = tmp_dir / "zone.json"

            # Write a 2-second 10fps clip with static frames then a moving block
            writer = cv2.VideoWriter(
                str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180)
            )
            for i in range(20):
                if i < 10:
                    writer.write(_make_frame(120))
                else:
                    offset = (i - 10) * 18
                    writer.write(_make_frame(120, box=(20 + offset, 40, 100 + offset, 140)))
            writer.release()

            zone_file.write_text(
                json.dumps(
                    {
                        "name": "TEST BAY",
                        "polygon": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]],
                        "line": [[0.5, 0.1], [0.5, 0.95]],
                    }
                ),
                encoding="utf-8",
            )

            # 1. Provenance check: --mode live must refuse a local file
            bad = subprocess.run(
                [sys.executable, str(ROOT / "auditor.py"), "--source", str(clip), "--mode", "live", "--dry-run", "--db", str(db_path)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Refusing to mislabel", bad.stderr + bad.stdout)

            # 2. Keyless dry-run with auto-threshold, night-guard, and zone+line annotation
            ok = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "auditor.py"),
                    "--source", str(clip),
                    "--mode", "replay",
                    "--gate-fps", "5",
                    "--auto-threshold",
                    "--warmup-frames", "4",
                    "--night-guard",
                    "--cadence", "0.2",
                    "--dry-run",
                    "--db", str(db_path),
                    "--zone", str(zone_file),
                    "--annotate", str(out_vid),
                    "--no-webify",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stdout + "\n" + ok.stderr)
            self.assertTrue(out_vid.exists())

            last_run = json.loads((tmp_dir / "last_run.json").read_text(encoding="utf-8"))
            self.assertEqual(last_run["mode"], "replay")
            self.assertGreater(last_run["sampled"], 0)
            self.assertGreater(last_run["gated"], 0)
            self.assertEqual(last_run["calls"], 0)

            conn = sqlite3.connect(db_path)
            try:
                runs_count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                events_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(runs_count, 1)
            self.assertEqual(events_count, last_run["sampled"])


if __name__ == "__main__":
    unittest.main()
