"""Tells the API the edge is alive, and keeps the edge's copy of its config.

The API marks the edge offline after EDGE_OFFLINE_AFTER_SECONDS (default 90 s)
without a heartbeat, so the default interval of 30 s leaves room for two misses.
"""
import logging
import threading
import time

from eventemitter import EdgeApi

log = logging.getLogger(__name__)

# A camera counts as streaming if a frame arrived this recently.
STREAMING_WITHIN_S = 5


class Heartbeat:
    def __init__(self, api: EdgeApi, framebuffer, camera_id: int | None = None, interval_s: float = 30):
        self.api = api
        self.framebuffer = framebuffer
        self.interval_s = interval_s
        self._camera_id_override = camera_id
        self.config: dict | None = None
        self._started = time.monotonic()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    # --- what the rest of the edge reads -----------------------------------
    @property
    def config_version(self) -> int | None:
        return self.config["version"] if self.config else None

    @property
    def camera_id(self) -> int | None:
        """CAMERA_ID if set, otherwise the drone camera from the API's config."""
        if self._camera_id_override is not None:
            return self._camera_id_override
        for camera in (self.config or {}).get("cameras", []):
            if camera.get("kind") == "drone" and camera.get("enabled", True):
                return camera["id"]
        return None

    # --- loop ----------------------------------------------------------------
    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()

    def _run(self):
        while not self._stop.is_set():
            self.beat()
            self._stop.wait(self.interval_s)

    def beat(self):
        """One heartbeat; fetches the config first if there is none or it changed."""
        try:
            if self.config is None:
                self.refresh_config()
            reply = self.api.heartbeat(self.config_version, int(time.monotonic() - self._started), self._cameras())
            if reply.get("config_changed"):
                self.refresh_config()
        except Exception as e:  # keep beating whatever happens
            log.warning("heartbeat failed: %s", e)

    def refresh_config(self):
        self.config = self.api.get_config()
        log.info("config version %s, camera %s", self.config_version, self.camera_id)

    def _cameras(self) -> list[dict]:
        if self.camera_id is None:
            return []
        last = self.framebuffer.last_frame_at
        streaming = last is not None and time.monotonic() - last < STREAMING_WITHIN_S
        return [{"camera_id": self.camera_id, "streaming": streaming}]
