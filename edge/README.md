# Edge / Nvidia Jetson
The edge runs inference on enabled cameras from `/edge/config` and publishes events to the backend.
It pulls each `rtsp_url` over TCP using PyAV. Each camera retries independently after 5, 10, 30,
then 60 seconds, repeating at 60 seconds until a frame arrives and resets the delay. A drone without
an `rtsp_url` pushes to `rtmp://<edge-host>:1935/live/stream` instead. Only one drone can use
this listener at a time. Fixed cameras without a URL are skipped.

The edge loads cameras and detection settings at startup and fetches them again when a heartbeat
reports a different config version. It starts and stops workers as cameras change, keeping unchanged
streams running. On a failed fetch it keeps the last successful configuration. Before the first
successful fetch it waits for configuration. Heartbeats report each camera's streaming status and
the applied version, and events carry the version used when they began.
Heartbeats also report elapsed edge application uptime in seconds, measured with a monotonic clock.

`confidence_threshold` is applied to inference, `min_frames` counts qualifying frames in one
event, and `cooldown_seconds` sets the minimum time between the starts of reported events for
the same camera. These are separate from the operator console's event-list filter.

## Detection model

By default, `edge/src/inference.py` loads the aerial/CCTV fine-tuned single-class (`person`)
weights at `edge/src/models/yolo26m_aerial.pt` (`1280 px`, FP16 on CUDA / FP32 on CPU). Set
`EDGE_MODEL_PATH` to override the checkpoint (for example, `models/yolo26m.pt` for the stock
COCO baseline). Full dataset, training, and benchmark details are documented in
`edge/docs/YOLO_FINE_TUNING.md`.
