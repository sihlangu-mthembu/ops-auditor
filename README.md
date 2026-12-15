# Ops Auditor

A motion-gated vision auditor for logistics yards. It watches a camera feed, decides **by itself** which frames are worth looking at, sends only those to a vision model, and reconciles what it saw against an invoice.

The interesting part isn't the vision model. It's the gate in front of it.

![Annotated frames from real yard footage](docs/contact_sheet.jpg)

Each frame is what the auditor actually emits: a bounding box around the vehicle, the plate it read — or `UNREAD` when it could not — with its confidence, and a live clock showing how long the visit has been open, how much of that the truck was moving, and how much it was sitting still.

```
camera / video ──► motion gate (OpenCV, local) ──► cloud VLM ──► SQLite ──► dashboard + annotated video
                        │
                        └── static frames stop here, for free
```

Note the second frame. The gate reads `STATIC` while the visit clock and the idle counter keep running. That is the point: presence and motion are different signals, and conflating them is how you either miss vehicles or burn your budget.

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
| `--dry-run` | off | run the gate, skip the API |
| `--probe-start` | on | analyse the first frame, so a parked truck is not invisible |
| `--annotate` | off | write an MP4 with boxes, plate labels and dwell clocks |
| `--frames-dir` | off | also export annotated PNGs of moving frames |
| `--box-hold` | `2.0` | seconds to keep a box after its detection |
| `--gap` | `60` | gap that still counts as one visit |

## Design notes

**Structured output, not prose.** The model is constrained to a Pydantic schema (`vehicle_present`, `vehicle_type`, `plate_readable`, `plate_text`, `confidence`, `scene`, `box_2d`). Unparseable output is rejected rather than stored, so the table stays queryable and a bad frame raises instead of silently inserting garbage.

**The overlay is derived, never live.** The annotated video is re-rendered from SQLite, not drawn during capture. That means the visual and the audit trail can never disagree, and you can restyle the output without paying for inference again.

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
- **Free-tier dependent.** The default model suits a free tier. Sustained production use needs a paid key and a cost review.

## Layout

```
auditor.py            ingest → gate → VLM → SQLite, plus the annotated renderer
episodes.py           turns point detections into visits with dwell/idle times
app.py                Streamlit: Feed · Gate economics · Invoice reconciliation
data/sample_invoice.csv   example billing data, 14 trips over 5 days
data/demo_invoice.csv     two trips billed for one visit, so variance bites
docs/contact_sheet.jpg    the stills shown at the top
demo/make_clip.py     synthetic yard clip, so the pipeline runs without footage
demo/diag_gate.py     prints the raw motion scores a clip produces
demo/rerender.py      re-draw the annotated video without paying for API calls
demo/contact_sheet.py builds the contact sheet from the annotated video
demo/inspect_db.py    prints every detection in the audit database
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

Python, OpenCV (gate and ingest), Gemini via `google-genai` (structured JSON output), Pydantic (schema), SQLite (audit trail), Streamlit + pandas (dashboard).

## Licence

MIT.
