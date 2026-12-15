import os
from pathlib import Path

# Configuration first: every module below may read the environment at import time.
# A variable already exported wins over the file.
from dotenv import load_dotenv

load_dotenv(os.environ.get("EDGE_ENV_FILE") or Path(__file__).resolve().parent.parent / ".env")
os.environ["YOLO_AUTOINSTALL"] = "False"  # never pip-install from inside the service

import logging  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402

from config import ConfigError, ConfigStore, DEFAULT_CACHE, heartbeat_seconds, parse_override  # noqa: E402
from eventbuffer import EventBuffer  # noqa: E402
from eventemitter import EdgeApi, EventEmitter  # noqa: E402
from EventManager import EventManager  # noqa: E402
from framebuffer import FrameBuffer  # noqa: E402
from heartbeat import Heartbeat  # noqa: E402
from scheduler import InferenceScheduler  # noqa: E402
from streaming import StreamCapture  # noqa: E402
from supervisor import DRONE_STREAM, RTSP, CameraSupervisor  # noqa: E402
from utils import require  # noqa: E402

log = logging.getLogger("edge")

# Docker sends SIGKILL 10 s after SIGTERM by default: stay below that in total.
STOP_TIMEOUT_S = float(os.environ.get("EDGE_STOP_TIMEOUT_S", "8"))
EDGE_RTMP_LISTEN = os.environ.get("EDGE_RTMP_LISTEN", "0").strip().lower() in ("1", "true", "yes")
EDGE_SCHEDULER_ENABLED = os.environ.get("EDGE_SCHEDULER_ENABLED", "1").strip().lower() not in ("0", "false", "no")
RTMP_URL = os.environ.get("RTMP_URL", "rtmp://0.0.0.0:1935/live/stream")
DRONE_STREAM_URL = os.environ.get("DRONE_STREAM_URL", "rtsp://mediamtx:8554/live/stream")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    api = EdgeApi(require("API_URL"), require("EDGE_API_KEY"))
    try:
        override = parse_override(os.environ.get("CAMERA_ID"))
    except ConfigError as e:
        raise SystemExit(str(e)) from None
    interval = heartbeat_seconds(os.environ.get("HEARTBEAT_SECONDS"))
    store = ConfigStore(os.environ.get("EDGE_CONFIG_CACHE", DEFAULT_CACHE))
    heartbeat = Heartbeat(api, {}, interval, store=store)
    # EVENT_BUFFER_MAX / EVENT_BUFFER_MAX_BYTES bound entries and bytes on disk.
    event_buffer = EventBuffer(os.environ.get("EVENT_BUFFER_DIR", "event_buffer"))
    event_emitter = EventEmitter(api, event_buffer)
    event_manager = EventManager(event_buffer, heartbeat)
    event_manager.start()
    event_emitter.start()

    from inference import Detector
    from worker import Worker
    # One detector per process, shared by the cameras (one consumer, one batch interface).
    # EDGE_MODEL_PATH selects .pt or a published .engine; a rejected engine falls back
    # to EDGE_MODEL_FALLBACK explicitly (ERROR log + metrics), never silently.
    recognizer = Detector()
    info = recognizer.info()
    log.info("detector: %s (%s output, input %s, fallback %s)", info["model"], info["layout"], info["imgsz"],
             "ACTIVE: " + info["fallback"]["reason"] if info["fallback"] else "no")

    scheduler = InferenceScheduler(recognizer) if EDGE_SCHEDULER_ENABLED else None
    if scheduler is not None:
        scheduler.start()

    def make_worker(runtime, source):
        fb = FrameBuffer(camera_id=runtime.camera.id)
        ext = scheduler is not None
        if source[0] == DRONE_STREAM:
            if EDGE_RTMP_LISTEN:
                capture = StreamCapture(fb, RTMP_URL, camera_id=runtime.camera.id, listen=True)
            else:
                capture = StreamCapture(fb, DRONE_STREAM_URL, camera_id=runtime.camera.id, listen=False)
            return Worker(event_manager, runtime.camera.id, capture=capture, framebuffer=fb,
                          recognizer=recognizer, runtime=runtime, external_inference=ext)
        if source[0] == RTSP:
            rtsp_url = source[2] if len(source) > 2 else runtime.camera.rtsp_url
            if not rtsp_url:
                log.warning("camera %s: fixed camera has no rtsp_url", runtime.camera.id)
                return None
            capture = StreamCapture(fb, rtsp_url, camera_id=runtime.camera.id, listen=False)
            return Worker(event_manager, runtime.camera.id, capture=capture, framebuffer=fb,
                          recognizer=recognizer, runtime=runtime, external_inference=ext)
        log.warning("camera %s: unsupported source %s", runtime.camera.id, source[0])
        return None

    supervisor = CameraSupervisor(make_worker, heartbeat, override=override,
                                  serve_fixed=os.environ.get("EDGE_SERVE_FIXED", "1") == "1",
                                  scheduler=scheduler)
    heartbeat.listeners.append(supervisor.apply)
    if not heartbeat.load_offline():
        log.warning("no stored configuration: waiting for the API (degraded, no camera attributed)")
    heartbeat.start()  # first beat now: downloads the configuration when needed

    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    stopping.wait()
    shutdown(supervisor, event_manager, event_emitter, STOP_TIMEOUT_S, heartbeat, scheduler=scheduler)


def shutdown(supervisor, event_manager, event_emitter, timeout, heartbeat=None, scheduler=None):
    """Stop configuration changes, scheduling, admission and capture, seal open episodes,
    persist what is queued and drain encoder and network within ``timeout``.
    The rest resumes on restart."""
    parts = 5 if scheduler is not None else 4
    budget = timeout / parts
    log.info("stopping (budget %.1fs)", timeout)
    if heartbeat is not None:
        heartbeat.stop(timeout=min(1.0, budget))
    if scheduler is not None:
        scheduler.stop(timeout=budget)
    supervisor.stop_all(timeout=budget)
    event_manager.stop(timeout=budget)
    event_emitter.stop(timeout=budget)
    log.info("stopped")


if __name__ == "__main__":
    main()
