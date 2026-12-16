# Edge / Nvidia Jetson
This module contains the source code for the edge device, which is to receive the video stream from the drone / drone controller (TBD), run inference, and publish results to backend.

The edge loads detection settings at startup and fetches them again when a heartbeat reports a
different config version. On a failed fetch it keeps using the last successfully loaded settings;
before the first successful fetch it uses the local model defaults, one qualifying frame, and no
cooldown. Heartbeats report the applied version, and events carry the version used when they began.
Heartbeats also report elapsed edge application uptime in seconds, measured with a monotonic clock.

`confidence_threshold` is applied to inference, `min_frames` counts qualifying frames in one
event, and `cooldown_seconds` sets the minimum time between the starts of reported events for
the same camera. These are separate from the operator console's event-list filter.
