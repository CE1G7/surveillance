import logging
import threading
import time

from eventemitter import EdgeApi

log = logging.getLogger(__name__)

STREAMING_WITHIN_S = 5  # a camera is "streaming" if a frame arrived this recently


class Heartbeat:
    def __init__(self, api: EdgeApi, cameras: dict, interval_s: float = 30):
        self.api = api
        self.cameras = cameras
        self.interval_s = interval_s
        self.config_version = 0  # latest version the API reports; events are stamped with it

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                self.beat()
            except Exception as e:
                log.warning("heartbeat failed: %s", e)
            time.sleep(self.interval_s)

    def beat(self):
        now = time.monotonic()
        cameras = [{"camera_id": cid, "streaming": fb.last_frame_at is not None
                    and now - fb.last_frame_at < STREAMING_WITHIN_S}
                   for cid, fb in self.cameras.items()]
        reply = self.api.heartbeat(self.config_version, None, cameras)
        self.config_version = reply["latest_config_version"]
