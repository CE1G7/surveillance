import logging
from urllib.parse import urlsplit

from worker import Worker

log = logging.getLogger(__name__)


def camera_sources(cameras):
    sources = {}
    listener = None
    for camera in cameras:
        if not camera["enabled"]:
            continue
        cid = camera["id"]
        url = camera.get("rtsp_url") or None
        if url:
            parsed = urlsplit(url)
            if parsed.scheme not in ("rtsp", "rtsps") or not parsed.hostname:
                raise ValueError("invalid RTSP URL")
        elif camera["kind"] != "drone":
            log.error("Skipping fixed camera %s without an RTSP URL", cid)
            continue
        elif listener is not None:
            log.error("Skipping drone %s: drone %s already uses the RTMP listener", cid, listener)
            continue
        else:
            listener = cid
        sources[cid] = (camera["name"], url)
    return sources


class CameraWorkers:
    def __init__(self, event_manager):
        self.event_manager = event_manager
        self.workers = {}

    def apply(self, cameras, config):
        sources = camera_sources(cameras)
        # Prepare replacements before interrupting any working streams.
        pending = {}
        for cid, (_, url) in sources.items():
            if cid not in self.workers or self.workers[cid].rtsp_url != url:
                pending[cid] = Worker(self.event_manager, cid, url, get_config=lambda: self.config)

        for cid in list(self.workers):
            if cid not in sources or cid in pending:
                self.workers.pop(cid).stop()

        self.config = config
        for cid, (name, _) in sources.items():
            worker = pending.get(cid) or self.workers[cid]
            worker.source.camera_name = name
            if cid in pending:
                worker.start()
                self.workers[cid] = worker
        return {cid: worker.framebuffer for cid, worker in self.workers.items()}

    def stop(self):
        for worker in self.workers.values():
            worker.stop()
