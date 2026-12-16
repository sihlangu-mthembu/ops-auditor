# Handoff: Ops Auditor

Everything another model or harness needs to take this over without re-deriving it.

**Repo:** <https://github.com/sihlangu-mthembu/ops-auditor> (public, `main`, commit `d0ddb02`)
**Local:** `C:\Users\Sihla\OneDrive\automation project portfolio\ops-auditor`
**Dashboard:** <http://localhost:8502> (may still be running; restart command below)
**Licence:** MIT

> Product invariant: never label a recording as live. `--mode` refuses to mislabel a source, `data/last_run.json` records provenance, and the dashboard shows `LIVE CAPTURE` or `REPLAY` with the capture age. Keep that property in every change.

## What this is

A motion-gated vision auditor for logistics and traffic cameras:

```
camera / video → motion gate (OpenCV, local) → cloud VLM → SQLite → dashboard + annotated MP4
                      │
                      └── static frames stop here, for free
```

- The gate is the product: it decides which frames are worth a paid model call.
- Live sources are real (HLS, YouTube live, JPEG snapshot cameras, webcam). Replay is a real file. There is no synthetic fallback; an unopenable source fails the run.
- Visits become dwell / idle / moving clocks; reconciliation compares observed visits to a truck invoice and marks unidentified visits `UNREAD`, not "no truck".

## Run it

```powershell
cd "C:\Users\Sihla\OneDrive\automation project portfolio\ops-auditor"
& ".\.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8502
```

```powershell
# replay: the yard clip the README documents
Invoke-WebRequest "https://assets.mixkit.co/videos/23011/23011-720.mp4" -OutFile out/yard_real.mp4
& ".\.venv\Scripts\python.exe" auditor.py --source out/yard_real.mp4 `
  --gate-fps 4 --gate-threshold 8 --cadence 2 --annotate out/annotated.mp4
& ".\.venv\Scripts\python.exe" demo/webify.py out/annotated.mp4

# live: HLS
& ".\.venv\Scripts\python.exe" auditor.py `
  --source "https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8" `
  --mode live --duration 60 --gate-fps 2 --gate-threshold 8 --cadence 5 --max-calls 12 `
  --save-frames out/live_frames --frames-dir out/live_keyframes `
  --annotate out/annotated_live.mp4 --zone data/zone_highway.json
& ".\.venv\Scripts\python.exe" demo/webify.py out/annotated_live.mp4

# live: YouTube (yt-dlp resolves it; 480p cap is applied)
& ".\.venv\Scripts\python.exe" auditor.py `
  --source "https://www.youtube.com/watch?v=FHJH2yMe6Hw" `
  --mode live --duration 60 --gate-fps 2 --gate-threshold 1.5 --cadence 4 `
  --save-frames out/live_frames --frames-dir out/live_keyframes `
  --annotate out/annotated_live.mp4 --zone data/zone_yard_live.json
```

The Live capture tab in `app.py` builds and executes the same command with a hard cap.

## File map

| path | responsibility |
|---|---|
| `auditor.py` | CLI, gate, prompt/schema, VLM call, SQLite writes, `render_annotation`, run record |
| `ingest.py` | `FileSource`, `StreamSource` (CamGear), `SnapshotSource`, `WebcamSource`; `open_source()` refuses unknown input |
| `episodes.py` | detection points → visits with dwell / idle / moving, gap splitting |
| `app.py` | Streamlit: Feed · Gate economics · Invoice reconciliation · Live capture |
| `data/zone_*.json` | normalised polygons; drawn and tested via `supervision.PolygonZone` |
| `data/sample_invoice.csv`, `data/demo_invoice.csv` | billing fixtures |
| `demo/webify.py` | transcode OpenCV `mp4v` → H.264 so browsers can play it |
| `demo/probe_live.py` | hash + motion per frame: proves whether a camera is actually updating |
| `demo/ask_frame.py` | one VLM call on a saved frame (cheap camera check) |
| `demo/rerender.py` | re-draw annotations from SQLite/saved frames, zero API calls |
| `demo/diag_gate.py` | noise floor and threshold calibration for a clip |
| `demo/contact_sheet.py` | stills → contact sheet (`--stills-from`, `--pick`, `--times`) |
| `demo/test_app.py` | headless Streamlit smoke test (`AppTest`) |
| `demo/pick_camera.py`, `demo/scan_sanral.py`, `demo/scan_streams.py` | camera discovery, thumbnail sheets |
| `docs/contact_sheet.jpg`, `docs/live_contact_sheet.jpg` | committed README evidence |
| `.env` | `GEMINI_API_KEY` (gitignored — rotate it; it has appeared in a transcript) |
| `data/last_run.json` | runtime provenance record (gitignored): mode, source, start/end, counts, paths |

## Audit trail

`events` table per sampled frame — including frames **not** sent to the model:

`run_id, video_ts, wall_ts, motion_score, gated, vlm_called, vehicle_present, vehicle_type, plate_text, confidence, scene, box_y0, box_x0, box_y1, box_x1, error`

`run_id` is a UTC timestamp. `data/last_run.json` is the dashboard's source of truth for LIVE/REPLAY:

```json
{
  "run_id": "20261216T093201Z", "mode": "live",
  "source": "https://www.youtube.com/watch?v=FHJH2yMe6Hw",
  "started": "...", "ended": "...",
  "sampled": 24, "gated": 8, "calls": 8,
  "gate_threshold": 1.5, "cadence": 4.0, "duration": 60.0,
  "annotated": "out\\annotated_live.mp4", "frames": "out\\live_frames",
  "keyframes": "out\\live_keyframes", "zone": "data\\zone_yard_live.json"
}
```

## Verified evidence (do not regress these)

- Real 60 s live capture, Amsterdam rail yard (16 Dec 2026, 09:32 UTC): 24 sampled, 8 gated, 8 paid calls, 6 train detections, 2 API `503`s logged as errors. One `UNREAD` visit at dwell 00:45 / idle 00:26 / moving 00:18.
- Replay yard clip: 39 sampled, gate skipped 72% (11 passed), 3 paid calls, real 720p Mixkit footage.
- Gate economics on replay: 4 fps sampling, threshold 8 measured with `demo/diag_gate.py` (noise floor ≈ 2.9).
- Dashboard smoke test passes; Chrome plays the H.264 copy (`out/*_web.mp4`); raw `mp4v` does not.

## Traps that will bite the next model

1. **`mp4v` is not browser-playable.** Always run `demo/webify.py` after `--annotate`; `app.py` prefers `<stem>_web.mp4`.
2. **Stale snapshot cameras.** SANRAL cameras returned byte-identical JPEGs 12 s apart. `demo/probe_live.py` prints hashes; a hash that never changes means the camera, not the gate.
3. **Night HLS is useless.** Caltrans at 01:20 local = headlight bloom; the model correctly finds nothing. Daylight or a lit yard only.
4. **HLS via CamGear warns about GStreamer.** It still works with the bundled backend; don't "fix" the warning by adding GStreamer unless you must.
5. **YouTube live URLs expire.** The Amsterdam link may be offline later; find a replacement with `demo/scan_streams.py`.
6. **Boxes are held, not tracked.** A box is carried only while the gate says `STATIC` and the visit is open; it is dropped on motion. Do not "smooth" it into fake tracking. `supervision` annotators draw it.
7. **The last visit stays open.** Dwell runs until a later detection or the page ends; `--gap` controls merging. The final visit in the live run shows a clock after the train has left.
8. **Plates are often `UNREAD`.** Never infer a plate. Reconciliation turns a shortfall into `unconfirmed` when unidentified visits exist.
9. **Streamlit blocks while capture runs.** The button shells out for `duration + 300` s. Acceptable locally; use a job queue for deployment.
10. **Streamlit API drift.** This repo uses `width="stretch"` (not `use_container_width`). Two servers on 8501/8502 will confuse you; kill stale listeners.
11. **PowerShell.** Git and Python stderr surface as `NativeCommandError` (exit 1 on successful push). `python -c` quoting breaks; write script files. `gh` is at `C:\Users\Sihla\tools\gh.exe`, not on PATH.
12. **One pip job per venv.** Concurrent installs cause `WinError 32`.
13. **`out/`, `.env`, `data/last_run.json`, `data/*.db` are gitignored.** Only `docs/` evidence is committed.

## Environment (tested)

Python 3.13 venv, `cv2 5.1.0`, `numpy 2.5.5`, `pandas 3.1.2`, `streamlit 1.68.0`, `supervision 0.33.4`, `vidgear 0.4.0`, `yt-dlp 2026.12.12`, `google-genai 3.9.0`, `pydantic 2.14.4`, `imageio-ffmpeg 0.8.2`.

Default VLM: `gemini-3.5-flash-lite` (`GEMINI_MODEL` overrides). Key in `.env`; **rotate it**. Cost guard: `--max-calls`; `--cadence 15` ≈ 2 h of monitoring inside a free tier.

## Ranked next steps

Completed in latest enhancement pass:
- **Tracking & Line-crossing zones** — `SimpleIoUTracker` + `supervision.TraceAnnotator` + optional `supervision.LineZone` (`"line": [[x0,y0],[x1,y1]]` in zone JSONs) in `auditor.py`.
- **Auto threshold & Night/low-contrast guard** — `--auto-threshold` (median + MAD noise floor) and `--night-guard` (`frame_quality` luma/contrast check) in `auditor.py` and the Live capture tab.
- **Auto H.264 webify** — `render_annotation()` now automatically transcodes to browser-playable `<stem>_web.mp4` via `demo/webify.py` (`--no-webify` to skip).
- **Multi-run history & Dashboard UX** — SQLite `runs` table + sidebar run selector (strictly isolated per `run_id`), Altair motion-score/threshold/VLM-call chart, gate cost-savings economics, custom invoice CSV upload, and CSV audit exports.
- **Tests & CI** — `tests/test_ops_auditor.py` (11 unit + keyless `--dry-run` end-to-end tests) and `.github/workflows/ci.yml`.

Remaining next steps:

1. **Plate OCR second pass** — only on frames the VLM already flagged (`fast-alpr`/PaddleOCR or a second cloud call), with the same `--max-calls` discipline.
2. **Deploy** — Streamlit Community Cloud / Fly.io, secrets via env, persistent `out/` storage.
3. **Background job queue** — replace blocking subprocess in Live capture tab for multi-user deployment.

## External resources

**Libraries**
- supervision docs: <https://supervision.roboflow.com/> · source: <https://github.com/roboflow/supervision>
- VidGear CamGear: <https://abhitronix.github.io/vidgear/latest/gears/camgear/overview/>
- yt-dlp: <https://github.com/yt-dlp/yt-dlp>
- google-genai: <https://googleapis.github.io/python-genai/> · keys: <https://aistudio.google.com/apikey>
- Streamlit AppTest: <https://docs.streamlit.io/develop/api-reference/app-testing>
- imageio-ffmpeg: <https://github.com/imageio/imageio-ffmpeg>

**Camera sources**
- Caltrans CCTV status (D3): <https://cwwp2.dot.ca.gov/data/d3/cctv/cctvStatusD03.json>
- Caltrans CCTV status (D4): <https://cwwp2.dot.ca.gov/data/d4/cctv/cctvStatusD04.json>
- Caltrans still example: <https://cwwp2.dot.ca.gov/data/d3/cctv/image/hwy5atpocket/hwy5atpocket.jpg>
- Caltrans HLS used above: <https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8>
- SANRAL i-TRAFFIC cameras: <https://www.i-traffic.co.za/cctv> (list: `POST /List/GetData/Cameras`, image: `/map/Cctv/<id>`)
- CamStreamer traffic gallery: <https://camstreamer.com/live/category-view?gallery_video_category_id=14>
- Amsterdam rail-yard stream used for the live evidence: <https://www.youtube.com/watch?v=FHJH2yMe6Hw>
- Mixkit yard clip: <https://mixkit.co/free-stock-video/freight-truck-arriving-at-the-warehouse-23011/>

**Repo entry points**
- README: <https://github.com/sihlangu-mthembu/ops-auditor#readme>
- Live evidence: <https://github.com/sihlangu-mthembu/ops-auditor/blob/main/docs/live_contact_sheet.jpg>
- Issues: <https://github.com/sihlangu-mthembu/ops-auditor/issues>

## Dropped work

The Anna AI Messenger bounty thread was abandoned by the user on 16 Dec 2026. Do not post it, submit it, or resume that pipeline unless explicitly asked. Its files remain in `C:\Users\Sihla\OneDrive\Marketing projects\anna-bounty`.
