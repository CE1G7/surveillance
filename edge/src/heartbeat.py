import logging
import threading
import time

from eventemitter import EdgeApi
from detection_config import AppliedConfig

log = logging.getLogger(__name__)

STREAMING_WITHIN_S = 5  # a camera is "streaming" if a frame arrived this recently


class Heartbeat:
    def __init__(self, api: EdgeApi, cameras: dict, interval_s: float = 30):
        self.started_at = time.monotonic()
        self.api = api
        self.cameras = cameras
        self.interval_s = interval_s
        self.config = AppliedConfig()

    @property
    def config_version(self):
        return self.config.version

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.sync_config()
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
        uptime = int(now - self.started_at)
        reply = self.api.heartbeat(self.config_version, uptime, cameras)
        if reply["latest_config_version"] != self.config_version:
            self.sync_config()

    def sync_config(self):
        try:
            config = AppliedConfig.from_response(self.api.get_config())
        except Exception as error:
            log.warning("could not load edge detection settings; keeping version %s: %s", self.config_version, error)
            return
        # Publish one immutable snapshot for all workers after validation.
        self.config = config
