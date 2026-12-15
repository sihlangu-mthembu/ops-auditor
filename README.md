# Ops Auditor

A motion-gated vision auditor for logistics yards. It watches a camera feed, decides **by itself** which frames are worth looking at, sends only those to a vision model, and reconciles what it saw against an invoice.

The interesting part isn't the vision model. It's the gate in front of it.

```
camera / video ──► motion gate (OpenCV, local) ──► cloud VLM ──► SQLite ──► dashboard
                        │
                        └── static frames stop here, for free
```

## Why the gate matters

A naive "send every frame to a VLM" pipeline is how these projects die. At 2 fps, an eight-hour yard shift is **57,600 frames**. Even at a generous per-image price that is an invoice nobody signs off on, and almost every one of those frames shows the same empty concrete.

Real yard footage is mostly nothing happening. Trucks arrive, sit, and leave. The gate measures frame-to-frame change on a 320 px greyscale copy — one resize, one blur, one absolute difference — and refuses to spend money when the answer is "still nothing".

On the bundled demo clip the gate discards **88% of sampled frames** — 14 of 120 — before any API call happens. And that clip is unusually busy: a truck is in shot for half of it. A real overnight yard is quieter still. That ratio is the headline number in the dashboard, because it is the number that decides whether the tool is affordable.

Reproduce it:

```bash
python demo/make_clip.py out/demo_yard.mp4
python auditor.py --source out/demo_yard.mp4 --dry-run --cadence 15
# run ...: sampled=120 motion_gated=14 vlm_calls=0
# gate skipped 88% of sampled frames
```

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

## Design notes

**Structured output, not prose.** The model is constrained to a Pydantic schema (`vehicle_present`, `vehicle_type`, `plate_readable`, `plate_text`, `confidence`, `scene`). Unparseable output is rejected rather than stored, so the table stays queryable and a bad frame raises instead of silently inserting garbage.

**A failed frame must not kill the run.** Exceptions are caught per frame and written to the `error` column with the timestamp, so a single bad decode doesn't lose an eight-hour shift.

**No local weights.** There is no PyTorch, no ultralytics, no downloaded checkpoint. Vision happens in the cloud; local work is resizing and subtraction. That keeps the deployable footprint small enough to run next to other things on a modest machine.

**Plates are read, never guessed.** The prompt explicitly forbids inferring a plate from a blurry frame, and `plate_readable` records the model's own honesty about it. A wrong plate is worse than no plate in a billing dispute.

## Limitations (read this before trusting a number)

- **Visits are not gate crossings.** `observed_visits` collapses detections of the same plate into episodes separated by a five-minute cooldown. That approximates a crossing but is not one: a truck that enters, leaves, and returns inside five minutes counts once; two trucks sharing a plate count together. A real deployment needs a line-crossing counter, which is a deliberate next step rather than something this build pretends to have.
- **Unreadable plates are invisible to reconciliation.** If the model can't read it, it isn't counted, so a low observed count can mean "didn't visit" or "couldn't read the plate". The dashboard shows readable detections separately for this reason.
- **Motion ≠ vehicle.** Trees, rain, shadows and people all trip the gate. The gate is a budget filter, not a classifier; the model is what decides whether there was a truck.
- **One camera, one angle.** Occlusion and night footage are untested here.
- **Free-tier dependent.** The default model suits a free tier. Sustained production use needs a paid key and a cost review.

## Layout

```
auditor.py            ingest → gate → VLM → SQLite
app.py                Streamlit dashboard (live audit + reconciliation)
data/sample_invoice.csv   example billing data, 14 trips
demo/make_clip.py     synthetic yard clip, so the pipeline runs without footage
demo/check_deps.py    dependency smoke test
demo/diag_gate.py     prints the raw motion scores a clip produces
```

`demo/diag_gate.py` is the tool to reach for first on a new camera: it tells you
what threshold that particular scene actually needs, rather than guessing.

## Next steps

1. Replace the cooldown heuristic with a proper line-crossing counter for true trip counts.
2. Add a plate-reading pass (dedicated OCR) only on frames the VLM already flagged, so it stays cheap.
3. Night-time handling: the gate threshold almost certainly needs to be scene-dependent.

## Stack

Python, OpenCV (gate and ingest), Gemini via `google-genai` (structured JSON output), Pydantic (schema), SQLite (audit trail), Streamlit + pandas (dashboard).

## Licence

MIT.
