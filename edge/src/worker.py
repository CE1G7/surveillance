"""Per-camera inference worker: paced detection -> tracker -> zones -> episodes -> EventManager."""
import logging
import os
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass

from config import CameraConfig, Detection, EdgeConfig
from data import Frame
from episodes import EpisodeMachine, Params
from EventManager import EventManager
from framebuffer import FrameBuffer
from tracking import CameraTracker, Detections
from zones import ZoneMap

log = logging.getLogger(__name__)
POLL_SECONDS = 0.25
DRONE_FPS = float(os.environ.get("DRONE_FPS", "12.0"))
FIXED_FPS = float(os.environ.get("FIXED_FPS", "2.0"))
FIXED_BURST_FPS = float(os.environ.get("FIXED_BURST_FPS", "6.0"))
MAX_CONSECUTIVE_ERRORS, ERROR_BACKOFF_S, ERROR_BACKOFF_MAX_S = 5, 0.5, 10.0
_AUTO_FPS, _REFUSED = object(), object()


@dataclass(frozen=True)
class CameraRuntime:
    version: int | None
    camera: CameraConfig
    detection: Detection
    zonemap: ZoneMap
    params: Params


def runtime_for(config: EdgeConfig, camera_id: int) -> CameraRuntime:
    if (cam := config.camera(camera_id)) is None:
        raise KeyError(f"camera {camera_id} not in configuration v{config.version}")
    return CameraRuntime(config.version, cam, config.detection, ZoneMap(cam.kind, cam.zones),
                         Params.for_camera(config.detection, cam.kind))


def default_runtime(camera_id: int, *, kind: str = "drone", confidence_threshold: float = 0.5,
                    cooldown_s: float = 20.0, min_frames: int = 3, zones=(), version=None, **overrides) -> CameraRuntime:
    det = Detection(confidence_threshold, cooldown_s, int(min_frames))
    cam = CameraConfig(camera_id, f"camera-{camera_id}", kind, 0, True, None, None, None if zones is None else tuple(zones))
    return CameraRuntime(version, cam, det, ZoneMap(kind, cam.zones), Params.for_camera(det, kind, **overrides))


class Worker:
    def __init__(self, eventmanager: EventManager, camera_id: int, recognizer=None,
                 framebuffer: FrameBuffer | None = None, *, capture=None, runtime: CameraRuntime | None = None,
                 tracker=None, target_fps=_AUTO_FPS, monotonic=time.monotonic, poll_s: float = POLL_SECONDS,
                 max_errors: int = MAX_CONSECUTIVE_ERRORS):
        runtime = runtime or default_runtime(camera_id)
        if runtime.camera.id != camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {camera_id}")
        if recognizer is None:
            from inference import Detector
            recognizer = Detector()
        self.recognizer, self.camera_id, self.kind = recognizer, camera_id, runtime.zonemap.kind
        self.framebuffer, self.capture = framebuffer or FrameBuffer(camera_id=camera_id), capture
        if self.capture is not None and getattr(self.capture, "on_disconnect", None) is None:
            self.capture.on_disconnect = self.on_stream_disconnect
        self.eventmanager, self.monotonic, self.poll_s, self.runtime = eventmanager, monotonic, poll_s, runtime
        self.tracker = tracker or CameraTracker(camera_id, self.kind)
        self.machine = EpisodeMachine(camera_id, runtime.zonemap, runtime.params, runtime.version)
        self._target_fps_cfg = _AUTO_FPS if target_fps is _AUTO_FPS else (0.0 if not target_fps else max(0.0, float(target_fps)))
        if runtime.zonemap.warning:
            log.warning("camera %s: %s", self.camera_id, runtime.zonemap.warning)
        self._lock, self._pending, self._stop = threading.RLock(), None, threading.Event()
        self.max_errors, self.consecutive_errors, self.fatal, self.stats = max(1, int(max_errors)), 0, None, Counter()
        self.thread = threading.Thread(target=self._run, name=f"worker-{camera_id}", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if self.capture is not None:
            self.capture.start()

    def stop(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._stop.set()
        cap_ok = True if self.capture is None else (self.capture.stop(timeout=max(0.0, deadline - time.monotonic())) is not False)
        if self.thread.is_alive() or self.thread.ident is not None:
            self.thread.join(max(0.0, deadline - time.monotonic()))
        if self.thread.is_alive():
            return False
        with self._lock:
            self._execute(self.machine.close(self.monotonic()))
        return cap_ok

    def target_fps(self) -> float:
        if self._target_fps_cfg is not _AUTO_FPS:
            return self._target_fps_cfg
        return DRONE_FPS if self.kind == "drone" else (FIXED_BURST_FPS if self.machine.candidates else FIXED_FPS)

    @property
    def healthy(self) -> bool:
        return (self.fatal is None and self.consecutive_errors < self.max_errors
                and (self.thread.ident is None or self.thread.is_alive() or self._stop.is_set()))

    def on_stream_disconnect(self, reason: str = "disconnect") -> None:
        with self._lock:
            self.stats["disconnects"] += 1
            self._execute(self.machine.close(self.monotonic()))

    def apply_config(self, runtime: CameraRuntime) -> bool:
        if runtime.camera.id != self.camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {self.camera_id}")
        with self._lock:
            self._pending = runtime
            if not self.thread.is_alive() or self._stop.is_set():
                return self._apply_pending()
        return True

    def _apply_pending(self) -> bool:
        with self._lock:
            runtime, self._pending = self._pending, None
            if runtime is None or runtime is self.runtime:
                return True
            decisions = self.machine.reconfigure(runtime.zonemap, runtime.params, runtime.version, self.monotonic())
            self.runtime = runtime
            self.stats["config_swaps"] += 1
            self._execute(decisions)
        if runtime.zonemap.warning:
            log.warning("camera %s: %s", self.camera_id, runtime.zonemap.warning)
        log.info("camera %s: configuration v%s applied", self.camera_id, runtime.version)
        return True

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if (delay := self.step()) > 0:
                    self._stop.wait(delay)
        except BaseException as e:
            self.fatal = f"{type(e).__name__}: {e}"[:200]
            log.critical("camera %s: inference loop died (%s)", self.camera_id, self.fatal)
            raise
        finally:
            with self._lock:
                self._execute(self.machine.close(self.monotonic()))

    def step(self) -> float:
        try:
            self._apply_pending()
            self.tick()
            try:
                frame = self.framebuffer.get_frame(timeout=self.poll_s)
            except queue.Empty:
                return 0.0
            t0 = self.monotonic()
            self.process(frame)
        except Exception as e:
            self.consecutive_errors += 1
            self.stats["errors"] += 1
            log.error("camera %s: frame failed (%d in a row): %s", self.camera_id, self.consecutive_errors, e)
            return min(ERROR_BACKOFF_MAX_S, ERROR_BACKOFF_S * (2 ** min(self.consecutive_errors - 1, 10)))
        self.consecutive_errors = 0
        fps = self.target_fps()
        return max(0.0, (1.0 / fps) - (self.monotonic() - t0)) if fps > 0 else 0.0

    def tick(self, now: float | None = None) -> None:
        self._apply_pending()
        with self._lock:
            self._execute(self.machine.tick(self.monotonic() if now is None else float(now)))

    def process(self, frame: Frame) -> None:
        self._apply_pending()
        self.stats["frames"] += 1
        meta = getattr(frame, "meta", None)
        epoch, fid = (meta.stream_epoch, meta.frame_id) if meta is not None else (0, frame.id)
        if not self.tracker.accepts(epoch, fid):
            self.stats["repeated" if epoch == self.tracker.epoch else "stale"] += 1
            return
        results = self.recognizer.recognize(frame.image)
        dets = results if isinstance(results, Detections) else Detections.from_results(results)
        now, size = (meta.captured_mono, meta.size) if meta is not None else (self.monotonic(), (frame.image.shape[1], frame.image.shape[0]))
        with self._lock:
            if meta is not None and getattr(self.framebuffer, "epoch", epoch) != epoch:
                self.stats["stale"] += 1
                return
            if (result := self.tracker.update(self.camera_id, epoch, fid, now, dets, frame.image, size)) is None:
                return
            self.stats["analysed"] += 1
            self._execute(self.machine.observe(frame, size, result.tracked, now))

    def _execute(self, decisions) -> None:
        for d in decisions:
            ep = d.episode
            try:
                if d.kind == "confirm":
                    session = None if self._stop.is_set() else self.eventmanager.confirm(
                        self.camera_id, self.framebuffer, list(d.frames), zone_id=ep.zone_id, config_version=ep.version)
                    accepted = session is not None and not getattr(session, "rejected", False)
                    ep.session = session if accepted else _REFUSED
                    self.stats["alerts" if accepted else "refused"] += 1
                elif d.kind == "extend" and ep.session not in (None, _REFUSED):
                    self.eventmanager.extend(ep.session, d.frames[0])
                elif d.kind == "exit" and ep.session not in (None, _REFUSED):
                    session, ep.session = ep.session, None
                    self.eventmanager.finish(session)
            except Exception:
                log.exception("camera %s: EventManager.%s failed", self.camera_id, d.kind)
                if d.kind == "confirm":
                    ep.session = _REFUSED
                    self.stats["refused"] += 1
