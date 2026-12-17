# Edge / Nvidia Jetson

This service ingests drone (MediaMTX RTSP or standalone RTMP) and fixed RTSP camera streams configured dynamically via `/api/v1/edge/config`, runs batched YOLO person detection with per-camera tracking and zone/episode confirmation, and publishes two-phase alerts (immediate alert + snapshot, then H.264 MP4 clip via Jetson NVENC with `libx264` fallback) to the backend API.

## Model selection (`EDGE_MODEL_PATH`)

Set `EDGE_MODEL_PATH` to a PyTorch checkpoint (`.pt`) or a TensorRT engine (`.engine`). If unset, the service defaults to `edge/src/models/yolo26m.pt`; if the configured model fails to load, it logs an error and falls back to `EDGE_MODEL_FALLBACK` (default `yolo26m.pt`, or `none` to fail fast).

To build a dynamic FP16 TensorRT engine directly on the Jetson with Ultralytics:

```bash
yolo export model=edge/src/models/yolo26m.pt format=engine imgsz=1280 half=True dynamic=True batch=4
```

Keep built `.engine` files outside Git (e.g. under `/mnt/data/surveillance_yolo/engines/published/`).
