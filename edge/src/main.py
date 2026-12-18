import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(os.environ.get("EDGE_ENV_FILE") or Path(__file__).resolve().parent.parent / ".env")
os.environ["YOLO_AUTOINSTALL"] = "False"

import json  # noqa: E402
import logging  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from config import ConfigError, ConfigStore, DEFAULT_CACHE, heartbeat_seconds, parse_override  # noqa: E402
from eventbuffer import EventBuffer  # noqa: E402
from eventemitter import EdgeApi, EventEmitter  # noqa: E402
from EventManager import EventManager  # noqa: E402
from framebuffer import FrameBuffer  # noqa: E402
from heartbeat import Heartbeat  # noqa: E402
from streaming import StreamCapture  # noqa: E402
from supervisor import DRONE_STREAM, RTSP, CameraSupervisor  # noqa: E402
from utils import require  # noqa: E402

log = logging.getLogger("edge")
STOP_TIMEOUT_S = float(os.environ.get("EDGE_STOP_TIMEOUT_S", "8"))
EDGE_RTMP_LISTEN = os.environ.get("EDGE_RTMP_LISTEN", "0").strip().lower() in ("1", "true", "yes")
RTMP_URL = os.environ.get("RTMP_URL", "rtmp://0.0.0.0:1935/live/stream")
DRONE_STREAM_URL = os.environ.get("DRONE_STREAM_URL", "rtsp://mediamtx:8554/live/stream")
HEALTH_FILE = os.environ.get("EDGE_HEALTH_FILE", "").strip()


def write_health(path: str | Path, payload: dict) -> None:
    """Atomically write liveness JSON for Docker HEALTHCHECK."""
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(p)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    api = EdgeApi(require("API_URL"), require("EDGE_API_KEY"))
    try:
        override = parse_override(os.environ.get("CAMERA_ID"))
    except ConfigError as e:
        raise SystemExit(str(e)) from None
    store = ConfigStore(os.environ.get("EDGE_CONFIG_CACHE", DEFAULT_CACHE))
    heartbeat = Heartbeat(api, {}, heartbeat_seconds(os.environ.get("HEARTBEAT_SECONDS")), store=store)
    event_buffer = EventBuffer(os.environ.get("EVENT_BUFFER_DIR", "event_buffer"))
    event_emitter = EventEmitter(api, event_buffer)
    event_manager = EventManager(event_buffer, heartbeat)
    event_manager.start()
    event_emitter.start()

    from inference import Detector
    from worker import Worker
    recognizer = Detector()
    info = recognizer.info()
    log.info("detector: %s (imgsz %s, fallback %s)", info["model"], info["imgsz"],
             "ACTIVE: " + info["fallback"]["reason"] if info["fallback"] else "no")

    def make_worker(runtime, source):
        cid = runtime.camera.id
        if source[0] == DRONE_STREAM:
            listen, url = EDGE_RTMP_LISTEN, (RTMP_URL if EDGE_RTMP_LISTEN else DRONE_STREAM_URL)
        elif source[0] == RTSP:
            listen, url = False, (source[2] if len(source) > 2 else runtime.camera.rtsp_url)
        else:
            return None
        if not url:
            return None
        fb = FrameBuffer(camera_id=cid)
        return Worker(event_manager, cid, capture=StreamCapture(fb, url, camera_id=cid, listen=listen),
                      framebuffer=fb, recognizer=recognizer, runtime=runtime)

    supervisor = CameraSupervisor(make_worker, heartbeat, override=override,
                                  serve_fixed=os.environ.get("EDGE_SERVE_FIXED", "1") == "1")
    heartbeat.listeners.append(supervisor.apply)
    if not heartbeat.load_offline():
        log.warning("no stored configuration: waiting for the API")
    heartbeat.start()

    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    while not stopping.is_set():
        if HEALTH_FILE:
            try:
                healthy = all(w.healthy for w in supervisor.workers.values())
                write_health(HEALTH_FILE, {"pid": os.getpid(), "ts": time.time(), "healthy": healthy})
            except OSError:
                log.warning("could not update health file %s", HEALTH_FILE)
        stopping.wait(10.0)
    shutdown(supervisor, event_manager, event_emitter, STOP_TIMEOUT_S, heartbeat, api=api)


def shutdown(supervisor, event_manager, event_emitter, timeout, heartbeat=None, api=None) -> bool:
    """Stop heartbeat, camera workers, event manager and emitter within ``timeout``."""
    deadline, ok = time.monotonic() + max(0.1, float(timeout)), True
    log.info("stopping (budget %.1fs)", timeout)
    if api is not None and hasattr(api, "cancel"):
        api.cancel()
    stages = ([("heartbeat", heartbeat.stop)] if heartbeat is not None else []) + [
        ("supervisor", supervisor.stop_all), ("event_manager", event_manager.stop), ("event_emitter", event_emitter.stop),
    ]
    for idx, (name, fn) in enumerate(stages):
        share = max(0.0, deadline - time.monotonic()) / max(1, len(stages) - idx)
        try:
            if fn(timeout=share) is False:
                ok = False
                log.warning("shutdown: %s did not finish within %.2fs", name, share)
        except Exception:
            ok = False
            log.exception("shutdown: %s failed", name)
    log.info("stopped (clean=%s, elapsed=%.2fs)", ok, max(0.0, float(timeout) - max(0.0, deadline - time.monotonic())))
    return ok


if __name__ == "__main__":
    main()
