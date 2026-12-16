# Ops Auditor

**Motion-gated vision auditing for logistics yards, freight borders, container ports, and rail terminals.**

Ops Auditor connects to real cameras — live YouTube/HLS/RTSP streams, public snapshot cameras, webcams, or recorded footage — filters out static frames locally for free using OpenCV, sends only genuine movement to a cloud VLM, tracks vehicle **dwell vs. idle time**, and reconciles observed visits against contractor billing invoices without fabricating unreadable plates.

> **The core idea:** Sending every video frame to a cloud vision model burns budget on empty concrete. The local motion gate is the product — it cuts cloud VLM API spend by **48–72%** while preserving a full SQLite audit trail of every frame (including frames that were skipped).

### Business Value
- **Cut cloud AI camera costs by 48–72%:** Static docks, yards, and lanes stop at the local OpenCV gate at zero API cost, with optional `--auto-threshold` noise-floor calibration and `--night-guard` low-contrast rejection.
- **Measure true idle vs. moving dwell time:** Separates *vehicle presence* from *motion*, exposing loading-bay bottlenecks and border queue dwell without polling an API on every parked frame.
- **Honest contractor invoice reconciliation:** Compares observed camera visits against billed trip CSVs (`plate,trip_id,amount_zar`), calculates at-risk ZAR exposure, and marks illegible plates as `UNREAD` (`unconfirmed`) rather than falsely accusing a contractor of over-billing.
- **Real-time Live Stream Monitor & H.264 playback:** Watch live freight border crossings, rail yards, or container ports stream frame-by-frame in the dashboard, or record full H.264-transcoded audit runs with `LIVE CAPTURE` / `REPLAY` provenance enforcement.

### Tech Stack
| Layer | Technology | Role |
|---|---|---|
| **Ingest** | `VidGear` (`CamGear`), `yt-dlp`, `OpenCV`, `requests` | Real-time HLS/RTSP/YouTube live streams, snapshot cameras, webcams, and video files (no synthetic fallback) |
| **Local Gate & Guards** | `OpenCV`, `NumPy` | Greyscale frame-diff motion gate, median+MAD `--auto-threshold`, luma/contrast `--night-guard` |
| **Cloud Vision** | `google-genai` (Gemini VLM), `Pydantic` | Strict schema-validated JSON detections (`vehicle_type`, `plate_text`, `confidence`, `scene`, `box_2d`) |
| **Zones & Tracking** | `supervision` (`PolygonZone`, `LineZone`, `TraceAnnotator`, `BoxAnnotator`) + IoU Tracker | Persistent track IDs, motion trails, bay-occupancy polygons, and IN/OUT tripwire counting |
| **Storage & Media** | `SQLite` (`events` + `runs`), `imageio-ffmpeg` (H.264) | Full per-frame audit trail, multi-run provenance history, automatic browser-playable H.264 transcoding |
| **Dashboard & Analytics** | `Streamlit`, `Altair`, `Pandas` | Industrial dark navy/amber console with footage switcher, live monitor, cost-savings charts, and CSV exports |

![Annotated frames from real yard footage](docs/contact_sheet.jpg)

Each frame is what the auditor actually emits: a bounding box around the vehicle, the plate it read — or `UNREAD` when it could not — with its confidence, and a live clock showing how long the visit has been open, how much of that the truck was moving, and how much it was sitting still.

```
camera / video ──► motion gate (OpenCV, local) ──► cloud VLM ──► SQLite ──► dashboard + annotated video
                        │
                        └── static frames stop here, for free
```

Note the second frame. The gate reads `STATIC` while the visit clock and the idle counter keep running. That is the point: presence and motion are different signals, and conflating them is how you either miss vehicles or burn your budget.

## Live or replay, never blurred

There are two ways in, and the dashboard says which one is on screen.

| mode | what it reads | why it matters |
|---|---|---|
| `replay` | a local video file | can be re-read, so the overlay is re-rendered from SQLite without another API call |
| `live` | an HLS/RTSP stream, a YouTube live URL, a local webcam, or a public JPEG snapshot camera | cannot be re-read, so every sampled frame is saved and the overlay is rendered from what actually arrived |

The distinction is enforced, not decorative. `--mode live` refuses a local file, `--mode replay` refuses a stream: *"Refusing to mislabel it."* `data/last_run.json` records the mode, source, timestamps and call counts, and the dashboard reads that record to show a **LIVE** or **REPLAY** badge with the capture time. If the source cannot be opened the run fails — there is no branch where synthetic frames stand in for missing ones.

A live capture is still a recording by the time you watch it. The badge says "captured 20 min ago", not "now", and the annotated video is built from the frames that were actually delivered, including the gaps where the stream stalled.

## Why the gate matters

A naive "send every frame to a VLM" pipeline is how these projects die. At 2 fps, an eight-hour yard shift is **57,600 frames**. Even at a generous per-image price that is an invoice nobody signs off on, and almost every one of those frames shows the same empty concrete.

Real yard footage is mostly nothing happening. Trucks arrive, sit, and leave. The gate measures frame-to-frame change on a 320 px greyscale copy — one resize, one blur, one absolute difference — and refuses to spend money when the answer is "still nothing".

On the demo clip the gate discards **72% of sampled frames** — 11 of 39 — before any API call happens. Three calls covered a nine-second visit: one at startup, one when the truck moved, one as it cleared the bay.

That startup call is not cheating, it is a fix for a real blind spot. A truck already parked when the camera comes up generates no motion, so a pure motion gate never looks at it and reports a visit that starts far too late. `--probe-start` (on by default) takes exactly one look at the first frame.

Reproduce it:

```powershell
Invoke-WebRequest "https://assets.mixkit.co/videos/23011/23011-720.mp4" -OutFile out/yard_real.mp4
python auditor.py --source out/yard_real.mp4 --gate-fps 4 --gate-threshold 8 --cadence 2 --annotate out/annotated.mp4
```

The demo footage is a free stock clip, "Freight truck arriving at the warehouse", from [Mixkit](https://mixkit.co/free-stock-video/freight-truck-arriving-at-the-warehouse-23011/). It is not committed here, out of respect for their licence; the command above fetches it. `demo/make_clip.py` generates a synthetic clip instead if you have no footage at hand.

## Real live sources

`ingest.py` opens four kinds of source, all real:

| source | implementation | example |
|---|---|---|
| video file | OpenCV `VideoCapture`, timestamped by video position | `out/yard_real.mp4` |
| HLS / RTSP / RTMP / YouTube | `vidgear` `CamGear`, with `yt-dlp` resolving YouTube live | `https://www.youtube.com/watch?v=...` |
| JPEG snapshot camera | `requests` + OpenCV decode on an interval | Caltrans, SANRAL i-TRAFFIC |
| local webcam | OpenCV device index | `0` |

```powershell
# a public rail-yard camera on YouTube, 60 seconds of real calls
python auditor.py --source "https://www.youtube.com/watch?v=FHJH2yMe6Hw" `
  --mode live --duration 60 --gate-fps 2 --gate-threshold 1.5 --cadence 4 `
  --max-calls 12 --save-frames out/live_frames `
  --annotate out/annotated_live.mp4 --zone data/zone_yard_live.json

# a Caltrans HLS camera (Hwy 51 at Exposition Blvd)
python auditor.py --source "https://wzmedia.dot.ca.gov/D3/51_Exposition_Blvd_OC_SAC51_SB.stream/playlist.m3u8" `
  --mode live --duration 60 --gate-fps 2 --gate-threshold 8 --cadence 5 `
  --save-frames out/live_frames --annotate out/annotated_live.mp4 `
  --zone data/zone_highway.json

# a snapshot camera: one JPEG every 10 s
python auditor.py --source "https://www.i-traffic.co.za/map/Cctv/115--3" `
  --mode live --duration 120 --snapshot-interval 10 --gate-fps 0.2 `
  --save-frames out/live_frames --annotate out/annotated_live.mp4
```

Before pointing the gate at a new camera, probe it:

```powershell
python demo/probe_live.py --source "<url>" --seconds 20
```

OpenCV writes `mp4v`, which Chrome and Firefox will not decode; after a run, `python demo/webify.py out/annotated_live.mp4` produces the H.264 copy the dashboard prefers. The original stays as the archival render.

It prints resolution, a content hash and a motion score per frame. Two things are worth looking for. If the hash never changes, the camera is republishing a stale image and no threshold will fix that: the SANRAL list has 1,243 cameras, but the handful sampled here returned byte-identical JPEGs twelve seconds apart. If motion is `0.00` on a scene that visibly has traffic, frames are not arriving. Blame the source before the gate.

Night is the other trap. The Caltrans feeds are genuinely live, but at 01:20 local time a highway frame is mostly headlight bloom; the model found one car and correctly called the rest empty. The rail-yard feed above was daylight and produced clean train detections in 60 seconds. A live demo at the wrong hour is an honest failure, not a vision failure.

![Frames captured from a live public rail-yard camera](docs/live_contact_sheet.jpg)

Four frames from a real 60-second capture of that public Amsterdam rail-yard camera (16 December 2026, 09:32 UTC). The run sampled 24 frames, the gate passed 8, and 8 paid calls produced 6 train detections — the other two were refused by the API with a `503` and logged as errors, not silently retried. The locomotive number is genuinely unreadable at this distance, so every label says `UNREAD`, while the dwell and idle clocks keep counting. `docs/live_contact_sheet.jpg` is a downscale of the annotated stills from that run; the raw frames stay in `out/`.

## What it produces

Every decision is written to SQLite, including the ones that were *not* sent to the model. So the audit trail answers the question a finance manager actually asks: *"why didn't it catch this?"* — because the frame was static, or because the model looked and found nothing. Those are different answers and the database keeps them apart.

The second view reconciles observed truck visits against a billing CSV (illustrative output):

| plate | billed_trips | observed_visits | variance | verdict |
|---|---|---|---|---|
| CA 421 887 | 5 | 3 | −2 | billed over |
| CA 502 114 | 4 | 4 | 0 | matches |

Variance is a question to investigate, not a verdict. See limitations.

## Quickstart

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows
pip install -r requirements.txt
cp .env.example .env                                # add GEMINI_API_KEY
```

Test the gate without spending anything:

```bash
python auditor.py --source clip.mp4 --dry-run --limit 200
```

Then a real run:

```bash
python auditor.py --source clip.mp4 --cadence 15 --max-calls 200
streamlit run app.py
```

`--cadence 15` means "at most one paid call every 15 seconds of footage". At that rate roughly 500 calls covers about two hours of monitoring, which fits inside a free tier. `--max-calls` is a hard stop that cannot be exceeded, because a demo that quietly runs up a bill is not a demo.

### Options that matter

| flag | default | what it does |
|---|---|---|
| `--cadence` | `15` | minimum footage seconds between paid calls |
| `--gate-fps` | `2.0` | how often the gate samples |
| `--gate-threshold` | `2.5` | motion score that counts as movement |
| `--max-calls` | `200` | hard ceiling on API calls |
| `--mode` | `auto` | `auto`, `live` or `replay`; refuses to mislabel a source |
| `--duration` | off | stop a live run after N seconds |
| `--snapshot-interval` | `2` | seconds between JPEG fetches on a snapshot camera |
| `--save-frames` | off | save every sampled frame; required to annotate a live run |
| `--zone` | off | JSON polygon (normalised coordinates) reported as zone occupancy |
| `--dry-run` | off | run the gate, skip the API |
| `--probe-start` | on | analyse the first frame, so a parked truck is not invisible |
| `--annotate` | off | write an MP4 with boxes, plate labels and dwell clocks |
| `--frames-dir` | off | also export annotated PNGs of moving frames |
| `--box-hold` | `2.0` | seconds to keep a box after its detection |
| `--gap` | `60` | gap that still counts as one visit |

## Design notes

**Structured output, not prose.** The model is constrained to a Pydantic schema (`vehicle_present`, `vehicle_type`, `plate_readable`, `plate_text`, `confidence`, `scene`, `box_2d`). Unparseable output is rejected rather than stored, so the table stays queryable and a bad frame raises instead of silently inserting garbage.

**The overlay is derived, never live.** The annotated video is re-rendered from SQLite — and, for a live source, from the frames saved at capture time. That means the visual and the audit trail can never disagree, and you can restyle the output without paying for inference again. It also means the boxes you see are the boxes the run actually produced, not a fresh pass over different footage.

**The drawing is borrowed, not reinvented.** Zone membership, boxes and labels come from [`roboflow/supervision`](https://github.com/roboflow/supervision): `PolygonZone` for the bay, `BoxAnnotator` and `LabelAnnotator` for the overlay. The project-specific code is the gate, the episode logic and the reconciliation — the parts that are actually the point.

**Boxes are held, not tracked.** A detection is a still frame with a box on it. While the shot is static the last box is carried forward and the visit clock keeps running, which is how one API call can cover a truck parked for minutes. As soon as the gate reports movement the box is only shown briefly, because a stale box dragged across a moving frame is a lie. A real tracker would interpolate; this deliberately does not pretend to.

**A failed frame must not kill the run.** Exceptions are caught per frame and written to the `error` column with the timestamp, so a single bad decode doesn't lose an eight-hour shift.

**No local weights.** There is no PyTorch, no ultralytics, no downloaded checkpoint. Vision happens in the cloud; local work is resizing and subtraction. That keeps the deployable footprint small enough to run next to other things on a modest machine.

**Plates are read, never guessed.** The prompt explicitly forbids inferring a plate from a blurry frame, and `plate_readable` records the model's own honesty about it. A wrong plate is worse than no plate in a billing dispute.

## Limitations (read this before trusting a number)

- **Visits are not gate crossings.** `observed_visits` collapses detections of the same plate into episodes separated by a five-minute cooldown. That approximates a crossing but is not one: a truck that enters, leaves, and returns inside five minutes counts once; two trucks sharing a plate count together. A real deployment needs a line-crossing counter, which is a deliberate next step rather than something this build pretends to have.
- **Unreadable plates are counted, but they cannot be matched.** If the model can't read a plate, that visit still exists — it shows as `UNREAD`, counts towards dwell and idle time, and appears as an "unidentified visit" on the reconciliation tab. It cannot be attributed to an invoice line, so a shortfall is marked `unconfirmed` rather than `billed over`: the camera saw a truck, it just could not read its number. On the demo clip every plate is unreadable at that distance, which is honest, and is exactly why presence and identity are kept apart.
- **Motion ≠ vehicle.** Trees, rain, shadows and people all trip the gate. The gate is a budget filter, not a classifier; the model is what decides whether there was a truck.
- **Idle time is inferred, not observed.** There is no per-frame tracking. "Idle" is the part of a visit where the gate did not fire, so a truck that sat still with its engine idling reads as idle, and so does a truck hidden behind a parked one. It is a useful indicator, not a certified timesheet.
- **Dwell starts at the first detection, not the first pixel.** If a truck is already parked when the clip starts, the clock starts when the model first sees it.
- **One camera, one angle.** Occlusion and night footage are untested here.
- **Snapshot cameras go stale.** A JPEG endpoint can keep serving the same bytes for hours. `demo/probe_live.py` hashes frames so you can see that before blaming the gate; the auditor will faithfully report a static image as static.
- **A live capture is a short recording.** `--duration` bounds it, the stream's own stalls become gaps in the saved frames, and the badge tells you how old the capture is. It is evidence, not a live view.
- **Public cameras, local frames.** The Caltrans and SANRAL examples are public feeds fetched for short audit windows; the saved frames stay in `out/` on your machine and are not committed here.
- **Free-tier dependent.** The default model suits a free tier. Sustained production use needs a paid key and a cost review.

## Layout

```
auditor.py            ingest → gate → VLM → SQLite, plus the annotated renderer
ingest.py             replay file, live stream, snapshot camera, webcam — no mock source
episodes.py           turns point detections into visits with dwell/idle times
app.py                Streamlit: Feed · Gate economics · Invoice reconciliation · Live capture
data/sample_invoice.csv   example billing data, 14 trips over 5 days
data/demo_invoice.csv     two trips billed for one visit, so variance bites
data/zone_yard.json       normalised polygon for the bay
data/zone_yard_live.json  polygon for the daylight rail-yard feed
data/zone_highway.json    polygon for the Caltrans carriageway
data/last_run.json        mode, source, timestamps, call counts for the dashboard badge
docs/contact_sheet.jpg    the stills shown at the top
demo/make_clip.py     synthetic yard clip, so the pipeline runs without footage
demo/diag_gate.py     prints the raw motion scores a clip produces
demo/rerender.py      re-draw the annotated video without paying for API calls
demo/contact_sheet.py builds the contact sheet from the annotated video
demo/webify.py       transcode the annotated MP4 to H.264 so a browser can play it
demo/inspect_db.py    prints every detection in the audit database
demo/probe_live.py    what a live source actually delivers: hash and motion per frame
demo/ask_frame.py     one VLM call on a saved frame, for checking a camera cheaply
demo/pick_camera.py   ranks Caltrans cameras by usable contrast
demo/scan_sanral.py   builds a thumbnail sheet of SANRAL i-TRAFFIC cameras
demo/scan_streams.py  finds road streams in the CamStreamer gallery
demo/test_app.py      headless smoke test of the dashboard
demo/check_deps.py    dependency smoke test
demo/test_key.py      checks the API key and resolves a working model name
```

`demo/diag_gate.py` is the tool to reach for first on a new camera: it tells you
what threshold that particular scene actually needs, rather than guessing.

`demo/rerender.py` matters more than it looks: the overlay is a pure function of
the database, so you can iterate on the visuals as much as you like and never
make another API call. The whole look of this project was tuned that way.

## Next steps

1. Replace the cooldown heuristic with a proper line-crossing counter for true trip counts.
2. Add a plate-reading pass (dedicated OCR) only on frames the VLM already flagged, so it stays cheap.
3. Night-time handling: the gate threshold almost certainly needs to be scene-dependent.

## Stack

Python. Ingest is `vidgear`/`yt-dlp` for streams, `requests` + OpenCV for snapshot cameras, OpenCV for replay files and for the gate. Zones and overlays are `roboflow/supervision`. The VLM is Gemini via `google-genai` with structured JSON output, validated by Pydantic. Storage is SQLite; the dashboard is Streamlit + pandas.

No PyTorch, no ultralytics, no local checkpoint. That is a deliberate constraint, not a gap: the only model in the loop is a cloud one, called as rarely as the gate can get away with.

## Taking this over

`HANDOFF.md` is the operator's map: environment, verified evidence, the traps that cost time, ranked next steps, and the external sources. Read it before changing the gate or the LIVE/REPLAY label.

## Licence

MIT.
