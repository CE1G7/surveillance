# MEASUREMENT-02 — QR-04 event delivery latency (edge → API)

Date: 2026-12-09 · Branch: `feature/chain-measurement`

## Result

**QR-04 (event delivered within 5 s) is not met: 0 of 9 real events arrived within budget.**

| Set | Events | Median | p95 | Min / max | Within 5 s |
|---|---|---|---|---|---|
| Single 4 s passes (run 2) | 8 | 21.5 s | 32.7 s | 16.8 / 32.7 s | 0 / 8 |
| All real events (run 1 + run 2) | 9 | 21.7 s | 1793.8 s | 16.8 / 1793.8 s | 0 / 9 |

Raw rows: [`qr04.csv`](qr04.csv). Latency = `received_at − detected_at`, both as stored by the API.

## The main finding: QR-04 is unachievable by design, not by hardware speed

The edge posts an event only **after the event has closed**, and before posting it
**re-runs YOLO on every frame the live worker skipped** (gap fill), then encodes the clip.
`detected_at` is the timestamp of the *first* frame with a person. So the measured
latency is roughly:

```
latency ≈ event duration                    (as long as a person stays in view — unbounded)
        + wait for the event to close       (20 processed frames with no person, or >10 s with no stream)
        + gap fill: YOLO on every skipped frame, one at a time
        + clip encode + POST
```

None of these terms is network delivery. The first two do not depend on hardware at all:
a person who stands in view for 60 s produces an alert no sooner than 60 s after they
appeared, on any device. Gap fill does depend on hardware, but only by moving the point
at which the edge falls behind: whenever per-frame inference is slower than the frame
interval, the worker skips frames, and the backlog it re-processes grows with the
length of the event. A faster device (e.g. the Orin) raises that threshold; it does not
remove the behaviour.

The evidence from this run:

- **Run 1** (continuous looped clip, ~2.5 min of people on screen, stopped manually):
  the event only closed when the stream stopped. It spanned 756 frames, of which the
  live worker had processed ~5; 751 were gap-filled at 1–2.4 s/frame (35 had already
  been evicted from the buffer). Latency: **1793.8 s (~30 min)**.
- **Run 2** (single 4 s passes): each event closed via the >10 s stale-stream path
  (≈11 s floor), then gap-filled 15–38 frames (2.8–17.4 s of inference), then encoded
  and posted. Latency: **16.8–32.7 s**. Even with zero gap fill, the 11 s close wait
  alone exceeds the budget.

**Suggested alternative:** emit the alert as soon as a detection is confirmed (e.g. the
`min_frames: 3` already in the API's detection config), with the event id, time,
camera, confidence, bbox and snapshot. Then attach the clip and full detail afterwards
via the existing idempotent `PUT` clip upload (the edge already generates the event id,
so the follow-up can reference it). QR-04 then measures one inference plus one HTTP
POST, which is plausibly sub-second, and gap fill and clip encoding move off the
alert path.

## Method

1. Edge (`edge/src/main.py`, unmodified) run on the laptop with
   `API_URL=http://localhost:8000`, `EDGE_DEVICE=cpu`, and
   `OPENCV_FFMPEG_CAPTURE_OPTIONS=listen;1` set in the shell before launch (see issue 2 below).
   Events filed under camera 2 (the drone camera, auto-selected from `/edge/config`).
2. Video in over RTMP from `test-client/stream_images.py` publishing
   `clips/cam-plaza-west.mp4` (4 s of real pedestrian footage) at 1280×720, 10 fps.
   - Run 1 (2026-12-09 ~16:23Z): `--loop`, stopped by hand after ~2.5 min.
   - Run 2 (2026-12-09 20:18–20:23Z): 8 single passes without `--loop`, each pass started
     only after the edge logged the previous event as delivered, so no events overlapped.
3. All 9 events were logged by the edge as `delivered (new)` and are stored in the API.
4. `measure_qr04.py` logs in as `user@example.com`, pages through `GET /api/v1/events`
   with `from=2026-12-09T16:20:00Z` (this excludes the 3 seeded demo events, whose
   timestamps are synthetic), and computes `received_at − detected_at`. p95 is
   nearest-rank.

The RTMP ingest path **was exercised** (Path A). No bypass script was used.

## What this measurement does and does not cover

- **CPU, not Orin.** YOLO (`yolo26m`) ran on the laptop CPU. Per-frame inference varied a
  lot between sessions on the same laptop: 1–2.4 s/frame in run 1 and ~0.2 s/frame
  median (0.16–1.6 s) in run 2, probably from machine load or power state. Absolute
  numbers will differ on the Orin. The design-driven terms above will not go away.
- **No real network hop.** Edge, API and Postgres were all on one machine via
  `localhost`. Network latency is ~0 here. On a real deployment it adds to every number.
- **Clock:** both timestamps come from the same machine clock (edge sets `detected_at`,
  API sets `received_at`), so there is no clock skew. On separate devices, clock sync
  becomes part of the error.
- **Small sample:** 9 events from one 4 s clip, one camera, one person-density
  pattern. That is enough to show the budget is missed by a wide margin, but not enough
  for a stable p95.
- **Test-clip artefacts:** a 4 s clip means short events. Real loitering produces longer
  events and therefore larger latencies (see run 1).
- **Zones not exercised:** the edge sends `zone_id: null` for every event (it does no
  zone test yet), so the seeded `fence01` zone played no part.
- **Measurement script:** the `measure_qr04.py` referenced in the brief did not exist on
  the machine, so the one in this folder is a re-implementation to the same spec.

## Edge issues found (for the edge owner)

1. **The edge does not load `edge/.env`.** `edge/.env` and `.env.example` exist and
   `main.py` says "see .env.example", but `python-dotenv` is not in
   `edge/requirements.txt` and nothing calls `load_dotenv()`. The file is silently
   ignored, and all variables must come from the shell.
   *Fix:* add `python-dotenv` to `edge/requirements.txt`, and at the top of
   `edge/src/main.py`, before anything reads `os.environ`:
   ```python
   from dotenv import load_dotenv
   load_dotenv()
   ```
   Note: this does **not** fix issue 2. A variable that `load_dotenv()` sets is still
   set too late for OpenCV.

2. **The RTMP listener never starts on Windows. The cause is not import order.**
   `streaming.py:9` sets `os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "listen;1"`,
   but nothing listens on 1935 and both sides fail with ffmpeg error -138. I tested it
   with OpenCV 5.1.0 in the edge venv:
   - set after `import cv2`: no listener
   - set before `import cv2`, in Python: **still no listener**
   - set in the shell before Python starts: listener works

   So moving the import in `main.py` will not help. On Windows, OpenCV's FFmpeg backend
   is a separate DLL that reads the environment through its own C runtime and does not
   see changes Python makes to `os.environ` after start-up. Linux (Orin) was not tested
   and may behave differently.
   *Fix (verified):* set the variable in the environment that launches the edge, e.g.
   PowerShell `$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "listen;1"` before `python main.py`,
   or `ENV OPENCV_FFMPEG_CAPTURE_OPTIONS=listen;1` in a Dockerfile / systemd unit. Add it
   to `.env.example` and the README as required. Change the comment on `streaming.py:9`,
   because as written it suggests the line is enough.
   *Untested option:* have `main.py` re-launch itself with the variable set if it is
   missing.

3. **Events are posted only after they close, after gap-fill re-inference (design
   issue; see "Main finding" above).** Relevant code:
   - `worker.py:11-12, 36-40`: close conditions
   - `framebuffer.py:57, 98`: gap fill runs YOLO on every skipped frame, one at a time
   - `EventManager.py:36, 39`: clip built before the POST; `detected_at` = first frame

   A continuous stream with people always in view never closes an event at all.
   *Fix:* send the alert on first confirmed detection, and upload the clip/detail as a
   follow-up.

4. **Long events lose frames from their clip.** The frame buffer holds 24 fps × 30 s.
   In run 1, 35 skipped frames had already been evicted before gap fill reached them
   ("clip will skip them").

5. **`zone_id` is always `null`** (`EventManager.py:42`, "the edge does no zone test
   yet"). Zones configured in the API are never applied on the edge.
