import os
from pathlib import Path

# Configuration first: every module below may read the environment at import time.
# A variable already exported wins over the file.
from dotenv import load_dotenv

load_dotenv(os.environ.get("EDGE_ENV_FILE") or Path(__file__).resolve().parent.parent / ".env")
os.environ["YOLO_AUTOINSTALL"] = "False"  # never pip-install from inside the service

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
HEALTH_FILE = os.environ.get("EDGE_HEALTH_FILE", "").strip()


def write_health(path: str | Path, payload: dict) -> None:
    """Atomically write liveness/status JSON for Docker HEALTHCHECK."""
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
    heartbeat.scheduler = scheduler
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

    def _health_payload():
        details = heartbeat.health_details()
        return {
            "pid": os.getpid(),
            "ts": time.time(),
            "model": info["model"],
            "fallback": bool(info["fallback"]),
            "healthy": details["healthy"],
            "degraded": details["degraded"],
            "overloaded": details["overloaded"],
            "consumer_healthy": details["consumer_healthy"],
            "consecutive_gpu_errors": details["consecutive_gpu_errors"],
            "last_success_at": details["last_success_at"],
            "applied_config_version": heartbeat.applied_config_version,
            "cameras": len(supervisor.workers),
            "camera_health": details["cameras"],
        }

    while not stopping.is_set():
        if HEALTH_FILE:
            try:
                write_health(HEALTH_FILE, _health_payload())
            except OSError:
                log.warning("could not update health file %s", HEALTH_FILE)
        stopping.wait(10.0)
    shutdown(supervisor, event_manager, event_emitter, STOP_TIMEOUT_S, heartbeat,
             scheduler=scheduler, api=api)


def shutdown(supervisor, event_manager, event_emitter, timeout, heartbeat=None,
             scheduler=None, api=None) -> bool:
    """Stop configuration changes, scheduling, admission and capture, seal open episodes,
    persist what is queued and drain encoder and network strictly within ``timeout``.
    The rest resumes on restart (even offline)."""
    deadline = time.monotonic() + max(0.1, float(timeout))
    log.info("stopping (budget %.1fs)", timeout)
    ok = True
    # P1-A03: close global admission FIRST before stopping heartbeat or scheduler.
    fence_all = getattr(supervisor, "fence_all", None)
    if fence_all is not None:
        try:
            fence_all()
        except Exception:
            ok = False
            log.exception("shutdown: fencing supervisor failed")
    if api is not None and hasattr(api, "cancel"):
        api.cancel()
    if heartbeat is not None:
        hb_rem = min(1.0, max(0.0, deadline - time.monotonic()))
        ok &= bool(heartbeat.stop(timeout=hb_rem))
    stages = []
    if scheduler is not None:
        stages.append(("scheduler", scheduler.stop))
    stages.extend([
        ("supervisor", supervisor.stop_all),
        ("event_manager", event_manager.stop),
        ("event_emitter", event_emitter.stop),
    ])
    for idx, (name, fn) in enumerate(stages):
        left = max(0.0, deadline - time.monotonic())
        share = left / max(1, len(stages) - idx)
        try:
            res = fn(timeout=share)
            if res is False:
                ok = False
                log.warning("shutdown: %s did not finish within %.2fs", name, share)
        except Exception:
            ok = False
            log.exception("shutdown: %s failed", name)
    log.info("stopped (clean=%s, elapsed=%.2fs)", ok, max(0.0, float(timeout) - max(0.0, deadline - time.monotonic())))
    return ok


if __name__ == "__main__":
    main()
