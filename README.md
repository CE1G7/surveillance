# Secure Drone Surveillance System for Critical Infrastructure

A proof-of-concept perimeter surveillance system combining **fixed IP cameras** with a **manually operated DJI Mavic Air drone** on a shared **NVIDIA Jetson AGX Orin** edge device, connected to a cloud backend, operator/administration dashboard, and TLS reverse proxy.

Developed as a Fall 2026 Master in Computer Engineering semester project (Group 7) at **Aalborg University (AAU)**, Department of Electronic Systems.

> **Documentation links:** [Edge service](edge/README.md) · [YOLO26m fine-tuning report](edge/docs/YOLO_FINE_TUNING.md) · [Cloud API & OpenAPI endpoints](api/README.md) · [Nginx reverse proxy & TLS](proxy/README.md)

---

## Overview

Fixed perimeter cameras leave blind spots across critical-infrastructure sites, while compact commercial drones have limited battery endurance (~21 min on a DJI Mavic Air) and cannot patrol continuously. This system combines both roles on a single on-site edge device:

1. **Continuous perimeter monitoring:** Two fixed PoE IP cameras stream H.264 video over RTSP to the Jetson AGX Orin, which runs real-time person detection within administrator-defined **regions of interest (ROIs)**.
2. **Timely alerting with visual evidence:** When a person is confirmed in a restricted area, the edge immediately dispatches an alert with an annotated JPEG snapshot (for low latency) and asynchronously uploads an H.264 MP4 clip once the intrusion episode concludes.
3. **Human-in-the-loop aerial verification:** Operators review alerts and evidence in the web dashboard and, when closer inspection is warranted, manually dispatch a DJI Mavic Air streaming live video over RTMP to the same edge device—without interrupting fixed-camera detection.
4. **Resilience and security:** Alerts and clips are atomically buffered on disk during network outages and delivered idempotently on reconnection, while access control, encryption, signed media URLs, and audit logging protect surveillance data end to end.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Site["Site Private Network (no public port forwarding)"]
        cams["Fixed PoE IP Cameras (x2)<br/>H.264 / RTSP pull"]
        drone["DJI Mavic Air + RC + iPhone<br/>(DJI GO 4) - Wi-Fi RTMP :1935"]
        edge["NVIDIA Jetson AGX Orin<br/>Edge App (PyAV, OpenCV/FFmpeg,<br/>YOLO26m TensorRT FP16, Disk Buffer)"]

        cams -->|RTSP over TCP| edge
        drone -->|RTMP push| edge
    end

    subgraph CloudVM1["Cloud VM 1 (Public Entry Point)"]
        proxy["Nginx Reverse Proxy<br/>TLS 1.2/1.3 (:443) · :80 -> :443<br/>Login Rate Limit · SSE Unbuffered"]
    end

    subgraph CloudVM2["Cloud VM 2 (Firewalled to Proxy IP)"]
        frontend["Dashboard SPA (frontend/)<br/>React + TypeScript served by Caddy (:80)"]
        api["Cloud Backend (api/)<br/>FastAPI REST + SSE (:8000)"]
        db[("PostgreSQL 18<br/>(internal network only)")]
        media[("Media Volume<br/>Snapshots & MP4 Clips")]

        api --- db
        api --- media
    end

    users["Operators & Administrators<br/>(Web Browser)"]

    edge -->|"Outbound HTTPS + X-Edge-Key"| proxy
    users -->|"HTTPS (REST & SSE)"| proxy
    proxy -->|"/api/*"| api
    proxy -->|"/"| frontend
```

### Hardware & Software Stack

| Layer | Component | Implementation / Hardware |
| --- | --- | --- |
| **Edge hardware** | On-site compute | NVIDIA Jetson AGX Orin Developer Kit (64 GB RAM, Ampere GPU, JetPack 6) |
| **Sensors** | Fixed cameras & drone | 2× PoE fixed IP cameras (RTSP/H.264); 1× manually piloted DJI Mavic Air via DJI GO 4 (RTMP push to `:1935/live/stream`) |
| **Edge application** | [`edge/`](edge/) | Python 3.12, Ultralytics YOLO26m (TensorRT FP16 @ `1280 px`), PyAV (RTSP pull), OpenCV/FFmpeg (built-in RTMP listener, no separate media server), atomic on-disk event buffer |
| **Cloud backend** | [`api/`](api/) | Python 3.12, FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 18, Pydantic v2, SSE live feed, signed local media volume |
| **Dashboard** | [`frontend/`](frontend/) | React 18, TypeScript, Vite (dev), Caddy 2 static file server (prod) |
| **Reverse proxy** | [`proxy/`](proxy/) | Nginx 1.27 Alpine with Let's Encrypt or self-signed TLS 1.2/1.3, HSTS, unbuffered SSE & streaming 200 MiB clip uploads |
| **CI/CD** | [`.github/workflows/`](.github/workflows/) | GitHub Actions per component running API & Edge tests and Frontend type-check/build, pushing images to GHCR (`ghcr.io/ce1g7/*:latest`; edge built multi-arch `linux/amd64`, `linux/arm64`) |

---

## Key Features

### Edge Detection & Outage Resilience ([`edge/README.md`](edge/README.md))
* **Concurrent multi-stream processing:** Dedicated ingest and inference worker threads per enabled camera (fixed RTSP cameras with independent `5 / 10 / 30 / 60 s` reconnect backoff, plus one drone RTMP listener on port `1935`).
* **Fine-tuned aerial & CCTV person detection:** Runs single-class (`person`) `yolo26m_aerial.pt` at `1280 px` (TensorRT FP16 cached on first Jetson start; PyTorch FP16/FP32 fallback via `EDGE_ENGINE`).
* **ROI filtering & configurable thresholds:** Fixed cameras check Intersection over Union (`IoU > 0.05`, `cv2.intersectConvexConvex`) between each person's bounding box and configured convex ROI polygons; drones and cameras without ROIs evaluate the full frame. Remote `confidence_threshold`, `min_frames`, and `cooldown_seconds` sync dynamically via 30 s heartbeats.
* **Two-step alerting & evidence:** Immediately queues an alert with a bounding-box-annotated JPEG snapshot as soon as `min_frames` is met, then asynchronously encodes an H.264 MP4 clip from the episode frames (backfilling gaps held in the 720-frame JPEG ring buffer) and uploads it under the same UUID.
* **Offline buffering & idempotency:** A dedicated sender thread prioritises alerts over clips, retries transient network and `5xx` errors with exponential backoff, and persists up to `200` undelivered events (JSON + MP4) atomically on disk (`event_buffer/`). Reconnection flushes oldest-first every `10 s`, and the API deduplicates by client UUID (`ON CONFLICT DO NOTHING`).

### Operator Console & Administration Dashboard ([`frontend/`](frontend/))
* **Operator console:** Camera grid with latest-detection snapshots, toggleable SVG ROI overlays, per-camera streaming indicators, edge online/offline & uptime badge, real-time SSE alert stream with `Late` tags (arriving > 5 s after detection), filterable paginated event search (area, camera, date range, min confidence, acknowledgement state), event acknowledgement (`starred`), and clip playback/download.
* **Administration panel:** User management (roles and area assignments), area and camera configuration, interactive ROI polygon editor over camera snapshots, remote edge detection settings with configuration sync state (`in_sync`, `pending`, `offline`, `unknown`), configurable evidence retention period (`1–365` days, default `7`), and filterable audit logs.

### Security & Privacy ([`api/README.md`](api/README.md) · [`proxy/README.md`](proxy/README.md))
* **Authentication:** Passwords hashed with Argon2id (timing-normalised login prevents user enumeration). Short-lived HS256 JWT access tokens (`15 min`) paired with single-use rotating refresh tokens (`7 days`) stored in PostgreSQL; reusing a rotated refresh token revokes all of that user's sessions.
* **Authorisation:** Server-side RBAC (`admin` vs. `operator`) and area-scoped permissions re-evaluated against the database on every request (`403` for admin-only endpoints; `404` for out-of-area resources to avoid existence disclosure).
* **Data & transport protection:** HTTPS (TLS 1.2/1.3, HSTS, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`) terminated at Nginx; login rate-limited to `10 req/min` per IP; camera RTSP URLs encrypted at rest with Fernet and hidden from operators; snapshots and clips served only through signed, time-limited URLs (`15 min`) with live access re-checks; edge requests authenticated with constant-time `X-Edge-Key` verification and streaming `200 MiB` upload limits.
* **Privacy & retention:** Continuous video is processed locally on the edge and only intrusion evidence is uploaded. An hourly API background job permanently deletes expired events and unreferenced media files based on UTC detection time.

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`edge/`](edge/) | Edge application (PyAV RTSP pull, OpenCV/FFmpeg RTMP listener, YOLO26m inference, event buffer, tests, and ML training/benchmark tools). See [`edge/README.md`](edge/README.md) and [`edge/docs/YOLO_FINE_TUNING.md`](edge/docs/YOLO_FINE_TUNING.md). |
| [`api/`](api/) | FastAPI cloud backend, SQLAlchemy models, Alembic migrations, retention worker, and PostgreSQL contract tests. See [`api/README.md`](api/README.md). |
| [`frontend/`](frontend/) | Production React + TypeScript operator console and administration dashboard (Vite dev / Caddy static prod). |
| [`proxy/`](proxy/) | Nginx TLS reverse proxy image and configuration templates. See [`proxy/README.md`](proxy/README.md). |
| [`deploy/`](deploy/) | Production Docker Compose stacks for Cloud VM 2 ([`docker-compose.backend.yml`](deploy/docker-compose.backend.yml)) and Cloud VM 1 ([`docker-compose.proxy.yml`](deploy/docker-compose.proxy.yml)). |
| [`docker-compose.dev.yml`](docker-compose.dev.yml) | All-in-one local development stack (`edge`, `api`, `frontend`, `db`). |
| [`docker-compose.jetson.yml`](docker-compose.jetson.yml) | Jetson AGX Orin Compose override (JetPack 6 base image, `nvidia` runtime, TensorRT FP16 engine cache volume). |
| [`test-client/`](test-client/) | Helper CLI ([`stream_images.py`](test-client/stream_images.py)) to stream local images/videos via FFmpeg to the edge RTMP listener for testing without a physical drone. |
| [`models/`](models/) | Stock COCO baseline weights (`yolo26m.pt`) kept for A/B testing or rollback via `EDGE_MODEL_PATH`; deployed aerial weights live at `edge/src/models/yolo26m_aerial.pt`. |
| [`dashboard/`](dashboard/) | Early standalone UI proposal with a mock backend (retained for reference; superseded by `frontend/`). See [`dashboard/README.md`](dashboard/README.md). |
| [`drone/`](drone/), [`infra/`](infra/) | Placeholder directories reserved for drone configuration and future Infrastructure-as-Code. |

---

## Getting Started

### Prerequisites

* **Docker** and **Docker Compose** (v2)
* **For Jetson AGX Orin:** JetPack 6 with the **NVIDIA Container Toolkit** configured (`runtime: nvidia`)
* **For running services or tests natively:** Python 3.12+ and Node.js 20+

### 1. Local Development Stack (x86 / Laptop)

Start the database, FastAPI backend, Vite frontend (with hot reload), and edge service together:

```bash
docker compose -f docker-compose.dev.yml up --build
```

In another terminal, apply migrations and seed the demo area, cameras, sample events, and demo accounts:

```bash
docker compose -f docker-compose.dev.yml exec api python -m app.db_setup
```

* **Dashboard:** `http://localhost:5173`
  * Demo admin: `admin@example.com` / password `string` (override with `SEED_PASSWORD`)
  * Demo operator: `user@example.com` / password `string`
* **API OpenAPI docs:** `http://localhost:8000/docs`
* **Edge RTMP ingest:** `rtmp://localhost:1935/live/stream`

> `docker-compose.dev.yml` and `.env.dev` use fixed demo secrets strictly for local development. Never reuse those values in a deployed environment.

### 2. Running on NVIDIA Jetson AGX Orin

Layer the Jetson override on top of the Compose file to use JetPack 6, GPU acceleration, and TensorRT FP16:

```bash
docker compose -f docker-compose.dev.yml -f docker-compose.jetson.yml up --build
```

* On the first start, `EDGE_ENGINE=engine` exports `yolo26m_aerial.pt` to a device-specific TensorRT FP16 engine (`1280 px`) and caches it in the `edge-models` Docker volume (the one-time export takes several minutes).
* To run PyTorch on CPU for comparison: `EDGE_ENGINE=pytorch EDGE_DEVICE=cpu docker compose -f docker-compose.dev.yml -f docker-compose.jetson.yml up`.

### 3. Simulating a Drone Stream (Without Physical Drone)

Use [`test-client/stream_images.py`](test-client/stream_images.py) to push a folder of images and/or videos as a continuous real-time RTMP stream to the edge listener:

```bash
pip install -r test-client/requirements.txt
python test-client/stream_images.py /path/to/media --url rtmp://localhost:1935/live/stream --fps 10 --loop
```

### 4. Production Deployment (Two-VM Cloud + On-Site Jetson)

Production splits the public reverse proxy from the backend services across two firewalled cloud VMs (see [`proxy/README.md`](proxy/README.md) and [`api/README.md`](api/README.md) for full details):

1. **Cloud VM 2 (Backend & Frontend):** Copy [`api/.env.example`](api/.env.example) to `deploy/backend.env`, populate production credentials and secrets (or generate secrets and the first admin with `python -m app.db_setup --admin-only`), firewall ports `80` and `8000` strictly to VM 1's IP, and run:
   ```bash
   cd deploy && docker compose -f docker-compose.backend.yml up -d
   ```
2. **Cloud VM 1 (Nginx Reverse Proxy):** Copy [`proxy/.env.example`](proxy/.env.example) to `deploy/.env` pointing `FRONTEND_UPSTREAM` and `API_UPSTREAM` at VM 2, provision `deploy/certs/{fullchain,privkey}.pem` (Let's Encrypt or self-signed), and run:
   ```bash
   cd deploy && docker compose -f docker-compose.proxy.yml up -d
   ```
3. **On-Site Jetson:** Configure `API_URL=https://<proxy-host>` and the matching `EDGE_API_KEY` (plus `REQUESTS_CA_BUNDLE` if using a self-signed certificate).

### Key Environment Variables

| Component | Variable | Default / Notes |
| --- | --- | --- |
| **Edge** | `API_URL`, `EDGE_API_KEY` | **Required.** Proxy/API base URL and shared secret matching the API. |
| **Edge** | `EDGE_ENGINE` | `pytorch` in dev; `engine` (TensorRT FP16) in `docker-compose.jetson.yml`. Also supports `onnx`, `openvino`. |
| **Edge** | `EDGE_MODEL_PATH` | `edge/src/models/yolo26m_aerial.pt`. Set to `models/yolo26m.pt` to roll back to stock COCO weights. |
| **Edge** | `EDGE_DEVICE`, `EDGE_IMGSZ` | Unset (auto GPU `0` if CUDA else `cpu`); `1280` default resolution. |
| **Edge** | `EVENT_BUFFER_DIR`, `EVENT_BUFFER_MAX` | `event_buffer` directory, `200` buffered events max. |
| **API** | `POSTGRES_{HOST,PORT,DB,USER,PASSWORD}` | **Required.** PostgreSQL connection settings. |
| **API** | `JWT_SECRET`, `EDGE_API_KEY`, `MEDIA_TOKEN_SECRET`, `RTSP_ENCRYPTION_KEY` | **Required.** Generated automatically into `.env` by `python -m app.db_setup` when omitted. |
| **API** | `EDGE_OFFLINE_AFTER_SECONDS`, `MEDIA_URL_TTL_SECONDS`, `MAX_CLIP_BYTES` | Optional tuning (`90`, `900`, `209715200`). See [`api/.env.example`](api/.env.example). |
| **Frontend** | `API_URL` (prod) / `VITE_DEV_API` (dev) | Leave `API_URL=""` behind Nginx (same-origin `/api`); dev proxies `/api` to `http://localhost:8000`. |
| **Proxy** | `FRONTEND_UPSTREAM`, `API_UPSTREAM` | Upstream `host:port` values substituted into Nginx config at container startup. |

---

## Testing & Verification

### Automated Checks

```bash
# Edge unit tests (CPU-only, no GPU or external datasets required)
cd edge
CUDA_VISIBLE_DEVICES="" YOLO_AUTOINSTALL=False pytest

# API contract & integration tests (requires a PostgreSQL test database)
cd api
TEST_DATABASE_URL=postgresql+psycopg://user:password@localhost/testdb \
  python -m unittest discover -s tests -v

# Frontend TypeScript check and production bundle build
cd frontend
npm ci && npm run build
```

---

## Detection Model & Evaluation Results

### Fine-Tuned YOLO26m Person Detector

Stock COCO `yolo26m.pt` at `640 px` misses most small overhead figures in drone footage. We fine-tuned standard `yolo26m` into a single-class (`person`) detector at `1280 px` on a leakage-audited split of **VisDrone2019-DET** + **COCO 2017** (`8,747` train / `846` val / `456` calibration images; best checkpoint at epoch 22). INT8 quantisation was tested and rejected after collapsing ground-level COCO AP50 (`81.40% → 52.98%`) for only ~6% speedup.

**VisDrone2019-DET val (`546` images, `13,907` persons):**

| Model | Runtime | AP50 | Small Recall (`<32 px`, @0.25) | Precision (@0.50) | Recall (@0.50) |
| --- | --- | :---: | :---: | :---: | :---: |
| Stock `yolo26m.pt` | PyTorch FP32, `640 px` | 36.13% | 9.54% | 92.96% | 9.87% |
| Stock `yolo26m.pt` | PyTorch FP16, `1280 px` | 56.25% | 24.61% | 94.32% | 23.87% |
| Fine-tuned `yolo26m_aerial.pt` | PyTorch FP16, `1280 px` | 75.45% | 59.89% | 91.83% | 52.48% |
| **Fine-tuned `yolo26m_aerial.pt`** | **TensorRT FP16, `1280 px`** | **75.68%** | **60.70%** | **91.96%** | **52.62%** |

* At `conf=0.25`, the deployed TensorRT FP16 engine reaches **80.20% precision / 69.94% recall** on VisDrone.
* On **300 ground-level COCO 2017 val images** (`884` persons, `1280 px` FP16), fine-tuning improved fixed-camera AP50 from **77.04% to 81.40%**, with **0 false positives** across `212` person-free traffic frames.
* Full methodology, dataset provenance, and reproducibility commands: [`edge/docs/YOLO_FINE_TUNING.md`](edge/docs/YOLO_FINE_TUNING.md).

### Prototype Verification Summary (Fall 2026 Report)

Across 29 mandatory requirements (`FR-01`–`FR-12`, `SEC-01`–`SEC-09`, `QR-01`–`QR-08`) evaluated on the prototype in seven test procedures (**TP-1** to **TP-7**), **22 passed**, **6 failed**, and **1 (`FR-09`)** was exercised across TP-1 and TP-3 without a standalone procedure:

| Procedure | Focus | Key Verified Results |
| --- | --- | --- |
| **TP-1** | Intrusion detection → dashboard | Live cameras on Jetson verified ROI filtering, unique UUIDs, and SSE alert delivery; failed `FR-02` (no continuous recording). |
| **TP-2** | 30 min concurrent 3-stream load | Sustained **10.00 fps** on 2 RTSP + 1 RTMP stream (`0.24 s` max frame gap), **120/120 (100%)** fixed-camera alerts registered ≤ `1.28 s` (medians `1.20 s` & `1.25 s`, target `5 s`), 49 local RTMP drone entries median `2.23 s` (max `2.36 s`), **0 restarts / 0 OOM kills**. |
| **TP-3** | Network outages & recovery | Three `10 min` outages: **33/33** buffered events delivered within **2.1–5.2 s** of reconnect (target `180 s`) with **0 loss, 0 duplicates**, intact UTC timestamps, `Late` badges, and matching clip SHA-256 digests. Offline status appeared in **70.4–89.1 s** (exceeds `30 s` target of `QR-04`). |
| **TP-4** | Storage exhaustion & retention | Cloud retention purged **103/103** expired events cleanly, but edge-side queue retained expired entries (`FR-12`), `ENOSPC` caused silent clip/event loss without warnings (`QR-03`), and continuous recordings do not exist (`QR-08`). |
| **TP-5** | Dashboard RBAC, search & audit | **117/117** auth probes enforced across 39 OpenAPI operations (`0` unauthorised successes), refresh-token rotation & reuse revocation verified, **20/20** filter combinations matched DB, and `81` audit entries leaked `0` secrets; denied requests (`403`/`404`) were not audit-logged (`SEC-09`). |
| **TP-6** | Edge-to-cloud security | HTTP `301` → HTTPS (**TLS 1.3**), `X-Edge-Key` enforced (`201` vs. `401`), malformed payloads rejected (`422`). |
| **TP-7** | Data protection & network bounds | Fernet-encrypted RTSP URLs verified in DB, signed media URL expiry verified (`401`), private site network & VM firewall rules confirmed. |

---

## Scope, Known Limitations & Future Work

This repository delivers a **proof-of-concept prototype**, not a production-hardened deployment.

### Known Prototype Gaps (From Verification)
* **Continuous local recording & pre-event footage (`FR-02`, `QR-08`):** Not implemented; event clips start from the first detected frame and rely on a volatile 720-frame in-memory ring buffer.
* **Disk-space monitoring & edge buffer persistence (`QR-03`, `FR-12`):** No disk-capacity warning or graceful pruning on `ENOSPC`, `docker-compose.jetson.yml` does not yet mount a host volume for `event_buffer`, and edge-buffered events are not purged locally when retention expires.
* **Offline detection latency (`QR-04`):** Current `30 s` heartbeat / `90 s` timeout reports edge loss in `70–89 s` instead of `≤ 30 s`.
* **Denied-access audit logging (`SEC-09`):** `403` and `404` authorisation failures are not recorded in the audit log.
* **ROI & detection refinements:** Replace bounding-box `IoU > 0.05` (`cv2.intersectConvexConvex`) with a bottom-centre (foot-point) point-in-polygon check to support concave ROIs and avoid missing small distant persons inside large polygons, and sweep confidence thresholds on site-recorded footage.
* **Security & operational hardening:** Pre-shared `X-Edge-Key` (mTLS / per-device certificates planned), unencrypted internal Nginx-to-API hop between cloud VMs, unauthenticated Wi-Fi RTMP hop and proprietary DJI radio link (documented residual risks), access tokens remaining valid until their 15 min expiry after logout, `:latest` container tags, manual VM provisioning (no IaC), and no automated frontend test suite yet.

### Explicitly Out of Scope
* Autonomous drone flight, waypoint execution, or drone telemetry (the DJI Mavic Air is flown manually with its original RC and DJI GO 4 exposes no telemetry over RTMP).
* Live video playback inside the operator console (the console presents latest-detection snapshots, streaming-status indicators, and recorded event clips).
* Facial recognition, cross-camera re-identification (Re-ID), multi-drone fleets, and live outdoor critical-infrastructure flights (constrained by EU A3 drone regulations; live DJI radio/phone latency remains to be measured end to end).

---

## Academic Project & Authors

* **Institution:** Aalborg University (AAU), Department of Electronic Systems — Master in Computer Engineering
* **Semester / Group:** Fall Semester 2026, Group 7
* **Authors:** Simonas Tarasauskas, Antonio Murillo Sevillano, Aleksander Michal Szota, Marius Sinkbæk Skovgaard
* **Supervisor:** Mustafa Özger
