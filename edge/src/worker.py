"""Per-camera inference worker: detection -> tracker -> zones -> N-of-M episodes -> EventManager."""
import logging
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

from config import CameraConfig, Detection, EdgeConfig
from data import Frame
from episodes import EpisodeMachine, Params
from EventManager import EventManager
from framebuffer import FrameBuffer
from tracking import TRACK_HIGH, CameraTracker, Detections
from zones import ZoneMap

log = logging.getLogger(__name__)

POLL_SECONDS = 0.25
ANNOTATE_CONF = float(os.environ.get("ANNOTATE_CONF", str(TRACK_HIGH)))
MAX_CONSECUTIVE_ERRORS = int(os.environ.get("WORKER_MAX_ERRORS", "5"))
ERROR_BACKOFF_S = float(os.environ.get("WORKER_ERROR_BACKOFF_S", "0.5"))
ERROR_BACKOFF_MAX_S = float(os.environ.get("WORKER_ERROR_BACKOFF_MAX_S", "10.0"))
_REFUSED = object()


@dataclass(frozen=True)
class CameraRuntime:
    version: int | None
    camera: CameraConfig
    detection: Detection
    zonemap: ZoneMap
    params: Params


def runtime_for(config: EdgeConfig, camera_id: int) -> CameraRuntime:
    cam = config.camera(camera_id)
    if cam is None:
        raise KeyError(f"camera {camera_id} not in configuration v{config.version}")
    return CameraRuntime(config.version, cam, config.detection, ZoneMap(cam.kind, cam.zones),
                         Params.for_camera(config.detection, cam.kind))


def default_runtime(camera_id: int, *, kind: str = "drone", confidence_threshold: float = 0.5,
                    cooldown_s: float = 20.0, min_frames: int = 3, zones=(), version=None,
                    **param_overrides) -> CameraRuntime:
    det = Detection(confidence_threshold, cooldown_s, int(min_frames))
    cam = CameraConfig(camera_id, f"camera-{camera_id}", kind, 0, True, None, None,
                       None if zones is None else tuple(zones))
    return CameraRuntime(version, cam, det, ZoneMap(kind, cam.zones),
                         Params.for_camera(det, kind, **param_overrides))


class Worker:
    def __init__(self, eventmanager: EventManager, camera_id: int, rtmp_url: str | None = None,
                 recognizer=None, framebuffer: FrameBuffer | None = None, min_frames: int | None = None, *,
                 capture=None, external_inference: bool = False, runtime: CameraRuntime | None = None,
                 tracker=None, monotonic=time.monotonic, poll_s: float = POLL_SECONDS,
                 max_errors: int = MAX_CONSECUTIVE_ERRORS, error_backoff_s: float = ERROR_BACKOFF_S,
                 error_backoff_max_s: float = ERROR_BACKOFF_MAX_S):
        if runtime is None:
            runtime = default_runtime(camera_id, min_frames=3 if min_frames is None else max(1, int(min_frames)))
        if runtime.camera.id != camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {camera_id}")
        if recognizer is None:
            from inference import Detector
            recognizer = Detector()
        self.recognizer = recognizer
        self.camera_id, self.kind = camera_id, runtime.zonemap.kind
        self.external_inference = bool(external_inference)
        self.framebuffer = framebuffer or FrameBuffer(camera_id=camera_id)
        self.capture = capture
        if self.capture is None and rtmp_url is not None:
            from streaming import RTMPServer
            self.capture = RTMPServer(self.framebuffer, rtmp_url, on_disconnect=self.on_stream_disconnect)
        elif self.capture is not None and getattr(self.capture, "on_disconnect", None) is None:
            self.capture.on_disconnect = self.on_stream_disconnect
        self.rtmp_server = self.capture
        self.eventmanager, self.monotonic, self.poll_s = eventmanager, monotonic, poll_s
        self.tracker = tracker or CameraTracker(camera_id, self.kind)
        self.runtime = runtime
        self.machine = EpisodeMachine(camera_id, runtime.zonemap, runtime.params, runtime.version)
        self._warn(runtime)
        self._lock = threading.RLock()
        self._config_lock = threading.Lock()
        self._pending: CameraRuntime | None = None
        self._has_candidate = threading.Event()
        self._scheduler = None
        self._stop = threading.Event()
        self.max_errors = max(1, int(max_errors))
        self.error_backoff_s, self.error_backoff_max_s = error_backoff_s, error_backoff_max_s
        self.consecutive_errors = 0
        self.last_error = self.fatal = None
        self._analysed_times: deque = deque(maxlen=60)
        self.stats = dict(frames=0, analysed=0, repeated=0, stale=0, alerts=0, refused=0,
                          config_swaps=0, errors=0, disconnects=0)
        self.thread = threading.Thread(target=self._run, name=f"worker-{camera_id}", daemon=True)

    def start(self) -> None:
        if not self.external_inference:
            self.thread.start()
        cap = self.rtmp_server if self.rtmp_server is not None else self.capture
        if cap is not None:
            cap.start()

    def stop(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._stop.set()
        cap_ok = True
        cap = self.rtmp_server if self.rtmp_server is not None else self.capture
        if cap is not None:
            if cap.stop(timeout=max(0.0, deadline - time.monotonic())) is False:
                cap_ok = False
        if self.thread.is_alive() or self.thread.ident is not None:
            self.thread.join(max(0.0, deadline - time.monotonic()))
        if self.thread.is_alive():
            return False
        with self._lock:
            self._execute(self.machine.close(self.monotonic()))
            self._sync_candidate()
        return cap_ok

    def _sync_candidate(self) -> None:
        active = bool(self.machine.candidates)
        was = self._has_candidate.is_set()
        if active:
            self._has_candidate.set()
            if not was and self._scheduler is not None and hasattr(self._scheduler, "notify"):
                self._scheduler.notify()
        else:
            self._has_candidate.clear()

    @property
    def has_active_candidate(self) -> bool:
        return self._has_candidate.is_set()

    @property
    def analysed_fps(self) -> float:
        if len(self._analysed_times) < 2:
            return 0.0
        span = self._analysed_times[-1] - self._analysed_times[0]
        return (len(self._analysed_times) - 1) / span if span > 0 else 0.0

    @property
    def healthy(self) -> bool:
        if self.fatal is not None or self.consecutive_errors >= self.max_errors:
            return False
        if self._scheduler is not None and not self._scheduler.camera_healthy(self.camera_id):
            return False
        return self.thread.ident is None or self.thread.is_alive() or self._stop.is_set()

    def on_stream_disconnect(self, reason: str = "disconnect") -> None:
        with self._lock:
            self.stats["disconnects"] += 1
            self._execute(self.machine.close(self.monotonic()))
            self._sync_candidate()

    def apply_config(self, runtime: CameraRuntime, wait: float | None = None) -> bool:
        if runtime.camera.id != self.camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {self.camera_id}")
        with self._config_lock:
            self._pending = runtime
        if wait is not None and (not self.thread.is_alive() or self._stop.is_set()):
            return self._apply_pending()
        return True

    def _apply_pending(self) -> bool:
        with self._config_lock:
            runtime, self._pending = self._pending, None
        if runtime is None or runtime is self.runtime:
            return True
        with self._lock:
            decisions = self.machine.reconfigure(runtime.zonemap, runtime.params, runtime.version, self.monotonic())
            self.runtime = runtime
            self.stats["config_swaps"] += 1
            self._execute(decisions)
            self._sync_candidate()
        self._warn(runtime)
        log.info("camera %s: configuration v%s applied", self.camera_id, runtime.version)
        return True

    def _warn(self, runtime: CameraRuntime) -> None:
        if runtime.zonemap.warning:
            log.warning("camera %s: %s", self.camera_id, runtime.zonemap.warning)
        if runtime.camera.zones_error:
            log.warning("camera %s: zone configuration rejected (%s)", self.camera_id, runtime.camera.zones_error)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                delay = self.step()
                if delay:
                    self._stop.wait(delay)
        except BaseException as e:
            self.fatal = f"{type(e).__name__}: {e}"[:200]
            log.critical("camera %s: inference loop died (%s)", self.camera_id, self.fatal)
            raise
        finally:
            with self._lock:
                self._execute(self.machine.close(self.monotonic()))
                self._sync_candidate()

    def step(self) -> float:
        try:
            self._apply_pending()
            self.tick()
            try:
                frame = self.framebuffer.get_frame(timeout=self.poll_s)
            except queue.Empty:
                return 0.0
            self.process(frame)
        except Exception as e:
            self.consecutive_errors += 1
            self.stats["errors"] += 1
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            log.error("camera %s: frame failed (%d in a row): %s", self.camera_id, self.consecutive_errors, self.last_error)
            return min(self.error_backoff_max_s, self.error_backoff_s * (2 ** min(self.consecutive_errors - 1, 10)))
        self.consecutive_errors = 0
        return 0.0

    def tick(self, now: float | None = None) -> None:
        self._apply_pending()
        with self._lock:
            self._execute(self.machine.tick(self.monotonic() if now is None else float(now)))
            self._sync_candidate()

    def _accept_frame(self, frame: Frame) -> bool:
        self._apply_pending()
        self.stats["frames"] += 1
        meta = getattr(frame, "meta", None)
        epoch, fid = (meta.stream_epoch, meta.frame_id) if meta is not None else (0, frame.id)
        if self.tracker.accepts(epoch, fid):
            return True
        self.stats["repeated" if epoch == self.tracker.epoch else "stale"] += 1
        return False

    def process(self, frame: Frame) -> None:
        if self._accept_frame(frame):
            self._apply_detections(frame, self.recognizer.recognize(frame.image))

    def consume_detections(self, frame: Frame, results) -> None:
        if self._accept_frame(frame):
            self._apply_detections(frame, results)

    def _apply_detections(self, frame: Frame, results) -> None:
        meta = getattr(frame, "meta", None)
        if meta is not None:
            epoch, fid, now, size = meta.stream_epoch, meta.frame_id, meta.captured_mono, meta.size
        else:
            epoch, fid, now = 0, frame.id, self.monotonic()
            size = (frame.image.shape[1], frame.image.shape[0])
        dets = results if isinstance(results, Detections) else Detections.from_results(results)
        with self._lock:
            if meta is not None and getattr(self.framebuffer, "epoch", epoch) != epoch:
                self.stats["stale"] += 1
                return
            result = self.tracker.update(self.camera_id, epoch, fid, now, dets, frame.image, size)
            if result is None:
                return
            self.stats["analysed"] += 1
            self._analysed_times.append(now)
            self._execute(self.machine.observe(frame, size, result.tracked, now))
            self._sync_candidate()
        if meta is not None and hasattr(self.framebuffer, "annotate"):
            objs = [o for o in result.objs if (o.conf or 0) >= ANNOTATE_CONF]
            try:
                self.framebuffer.annotate(meta, objs)
            except Exception:
                log.exception("camera %s: annotate failed", self.camera_id)

    def _execute(self, decisions) -> None:
        em = self.eventmanager
        for d in decisions:
            ep = d.episode
            if d.kind == "confirm":
                if self._stop.is_set():
                    ep.session = _REFUSED
                    continue
                try:
                    session = em.confirm(self.camera_id, self.framebuffer, list(d.frames),
                                         zone_id=ep.zone_id, config_version=ep.version)
                except Exception:
                    log.exception("camera %s: EventManager.confirm failed", self.camera_id)
                    session = None
                accepted = session is not None and not getattr(session, "rejected", False)
                ep.session = session if accepted else _REFUSED
                self.stats["alerts" if accepted else "refused"] += 1
            elif d.kind == "extend" and ep.session not in (None, _REFUSED):
                try:
                    em.extend(ep.session, d.frames[0])
                except Exception:
                    log.exception("camera %s: EventManager.extend failed", self.camera_id)
            elif d.kind == "exit" and ep.session not in (None, _REFUSED):
                session, ep.session = ep.session, None
                try:
                    em.finish(session)
                except Exception:
                    log.exception("camera %s: EventManager.finish failed", self.camera_id)
