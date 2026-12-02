# Operator console — Project 9, Group 7

Frontend for the secure drone surveillance system, plus a mock backend that
speaks the real wire contract so the UI can be built and demonstrated before
the Jetson, the cloud backend and the cameras exist.

## Two cameras, one plaza

`cam-plaza-west` and `cam-plaza-east` cover the same plaza from different
positions, with partially overlapping fields of view. The hatched strip in each
pane is ground both cameras can see; outside it, each camera is the only
witness, and whatever is behind the building is visible to one of them only.

Each camera is detected and tracked **independently**, so the same person gets
a *different* track id from each tracker. That is the real situation and the
real problem: without association, one intruder in the shared strip raises two
alerts and the operator's count is wrong exactly when it matters.

The edge associates them by position and time — both sightings inside the
shared strip within 0.5 s — and raises **one** event naming both cameras
(`also_seen_by`, `correlation_id`, shown as a `2 CAMS` badge). This is
deliberately naive: it uses no appearance features and will mis-associate when
two people are in the strip at once. Proper cross-camera re-identification is
out of scope for this project and should be named as such in the report, not
quietly implied to work.

### Honest limitation of the demo footage

The two views are crops of one wide shot, so they share a viewpoint. Real
cameras in two positions give parallax — genuinely different occlusion, one
seeing behind a wall the other cannot. The data story (overlap, handoff,
independent track ids, association) is exact; the optics are a stand-in. Film
60-90 s from two positions with two phones and run `tools/extract.py` on each
to replace it.

## The detections are real

The boxes in this demo were produced by **YOLOv8n + ByteTrack**, run offline
over the two sample videos with `tools/extract.py`. They are model output, not
animation. The mock edge node replays them in sync with the video, so a box
always sits on the frame it belongs to.

What that does and does not prove:

- It DOES show real detection, real tracking with stable IDs, the zone test on
  the ground-contact point, and the full event path through to the dashboard.
- It does NOT show Jetson performance. This ran on a laptop CPU, not TensorRT
  on an Orin, and nothing here is a latency measurement. Say so when demoing.

To run it on your own footage:

    python3 tools/extract.py my-video.mp4 --detector yolo --out cam-fixed-1.json
    ffmpeg -i my-video.mp4 -c:v libx264 -pix_fmt yuv420p -an frontend/public/media/cam-fixed-1.mp4

## Status: this is a PROPOSAL, not a decided stack

The dashboard stack is listed as an open question in the project brief. This
scaffold proposes React + TypeScript + Vite and exists so the group has
something concrete to accept, change or reject. Nothing here is binding.

## Run

    docker compose up --build

- UI:   http://localhost:5173
- API:  http://localhost:8080/api/health

Without Docker:

    cd mock-server && npm install && npm start
    cd frontend    && npm install && npm run dev

## Requirement mapping

Everything in the UI traces to a project requirement. Use these IDs in commits.

| ID | Requirement | Where it lives |
|---|---|---|
| FR-04 | Events only for persons inside a configured zone | Zone drawn on the overlay; in-zone detections red, out-of-zone grey; every event names its zone |
| FR-10 | Events stored locally while disconnected, delivered without duplicates | `idempotency_key` on every event; client dedups in `useDetectionStream`; queued count in the edge-node panel; late arrivals marked |
| FR-19 / FR-20 | Authentication and roles enforced server-side | Admin config panel hidden for operators; server returns 403 regardless of what the UI shows |
| QR-04 | 95 % of alerts shown within 5 s | Per-event age against a 5 s budget; count of unacknowledged events past it |
| QR-02 | Each camera analysed ≥ 1/s while the drone stream is active | Analysed fps per camera in the caption and the node panel |
| SEC-01 | Browser ↔ cloud encrypted | TLS terminated at the Caddy proxy (`proxy/Caddyfile`) |
| D5 | Priority mode: drone airborne, fixed cameras drop to ~1 fps analysed | Banner plus per-camera fps; "still recording" stated explicitly |

## What this deliberately does NOT have

**Drone telemetry.** No battery, altitude, heading or RC link. The Mavic Air is
flown manually with its original controller and exposes no telemetry to the
edge device. An earlier draft of this dashboard showed those fields; they were
fiction and have been removed. If anyone asks for them back, the answer is that
the data does not exist in this system.

## Demonstrating the hard requirements

The mock misbehaves on purpose. Two endpoints let you trigger it on demand
rather than waiting for the random cycle — useful in a supervisor meeting:

    curl "localhost:8080/api/_sim/uplink?state=offline"   # events queue on the edge
    curl "localhost:8080/api/_sim/uplink?state=online"    # burst delivery + one duplicate
    curl "localhost:8080/api/_sim/priority?on=true"       # priority mode / fps drop

The reconnect burst deliberately includes one redelivered event. The UI must
swallow it silently — that is FR-10 working, and it is visible as the event
count NOT jumping.

## Layout

    tools/extract.py                              YOLOv8n + ByteTrack -> per-frame JSON
    frontend/public/media/                        the two sample videos (H.264)
    mock-server/data/                             precomputed detections
    frontend/src/types.ts                         wire contract (source of truth)
    frontend/src/lib/useDetectionStream.ts        WS client: reconnect, dedup, jitter buffer, watchdog
    frontend/src/components/DetectionOverlay.tsx  normalised bbox -> screen pixels, zone rendering
    mock-server/server.js                         simulated edge: detections, events, outages, priority mode
    docker-compose.yml                            cloud host, base
    docker-compose.override.yml                   dev (auto-loaded)
    docker-compose.prod.yml                       prod: proxy serves built assets
    proxy/Caddyfile                               TLS, routing, security headers

Compose files map to MACHINES, not components: one for the cloud host, a
separate one for the Jetson. Everything in a file shares a network and a
lifecycle.

## Going live

1. Point `VITE_WS_URL` / `VITE_API_URL` at the real cloud backend.
2. Point the `<video>` elements at MediaMTX (WebRTC or LL-HLS output) instead
   of the local files. `CameraPane` already reads its dimensions from the
   element, so any resolution works.
3. Measure glass-to-glass lag and pass it as `framesFor(cam, lagMs)`. The drone
   path is estimated at 4–5 s and has never been measured — that number is both
   a UI parameter and a line in the report's evaluation.
4. Delete `mock-server/` and the `_sim` endpoints.

## Not measured

No performance figure in this repo is real. The 5 s budget is a provisional
target, the fps values are simulated, and the latency numbers come from the
mock. Nothing here should be cited as a result.
