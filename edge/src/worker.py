"""Inference loop of one camera.

Per new analysed frame: detector (input threshold ``EDGE_CONF_LOW``) -> tracker of
this camera and stream epoch -> zones -> temporal state machine -> decisions for
the EventManager. Disk, encoder and network never run here, so none of them can
hold up the next frame.

The applied configuration is an immutable :class:`CameraRuntime` swapped in only
*between* frames: the frame being analysed finishes under the snapshot it started
with, and its decisions carry that snapshot's ``config_version``. With ``wait``,
:meth:`Worker.apply_config` reports whether the swap really happened: a
reconfiguration that raises is rolled back (the worker keeps running the previous
version) and reported as a failure, so the configuration is never confirmed.

``stop()`` fences the worker first: from then on no new alert is confirmed (a frame
still in flight may only extend an episode already notified), even if the loop is
still busy and ``stop()`` returns ``False`` (draining).

The loop is supervised: an exception while analysing one frame is logged and
counted, the loop backs off (bounded) and goes on; after ``MAX_CONSECUTIVE_ERRORS``
failures in a row, or if the thread dies, the worker reports itself unhealthy
(``healthy``), which the heartbeat turns into ``streaming=False``. A result whose
capture became stale *during* inference or tracking (new stream epoch, another
capture session) is discarded before it can touch the episodes: the capture is
checked again after the tracker, right before the episodes decide.
"""
import inspect
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

from config import CameraConfig, Detection, EdgeConfig
from data import Frame
from EventManager import EventManager
from episodes import EpisodeMachine, Params
from framebuffer import FrameBuffer
from tracking import TRACK_HIGH, CameraTracker, Detections
from zones import ZoneMap

log = logging.getLogger(__name__)

POLL_SECONDS = 0.25   # wait for a frame at most this long, then run the timers
MAX_CONSECUTIVE_ERRORS = 5
ERROR_BACKOFF_S = 0.1
ERROR_BACKOFF_MAX_S = 5.0
ANNOTATE_CONF = TRACK_HIGH  # boxes drawn in the recording (weak ones only feed the tracker)


@dataclass(frozen=True)
class CameraRuntime:
    """Everything a worker decides with, from one applied configuration version."""
    version: int | None
    camera: CameraConfig
    detection: Detection
    zonemap: ZoneMap
    params: Params


def runtime_for(config: EdgeConfig, camera_id: int, kind: str | None = None, **param_overrides) -> CameraRuntime:
    """The runtime of ``camera_id`` under ``config``. ``kind`` overrides the camera's
    kind (a drone stream filed under a fixed camera keeps drone semantics only if asked)."""
    cam = config.camera(camera_id)
    if cam is None:
        raise KeyError(camera_id)
    kind = kind or cam.kind
    zonemap = ZoneMap(kind, cam.zones)
    return CameraRuntime(config.version, cam, config.detection, zonemap,
                         Params.for_camera(config.detection, kind, **param_overrides))


def default_runtime(camera_id, kind="drone", min_frames=3, confidence_threshold=0.5, cooldown_s=20.0,
                    zones=(), version=None, **param_overrides) -> CameraRuntime:
    """A runtime without an API configuration (tests, tools)."""
    detection = Detection(confidence_threshold, cooldown_s, int(min_frames))
    cam = CameraConfig(camera_id, f"camera-{camera_id}", kind, 0, True, None, None,
                       None if zones is None else tuple(zones))
    return CameraRuntime(version, cam, detection, ZoneMap(kind, cam.zones),
                         Params.for_camera(detection, kind, **param_overrides))


class Worker:
    def __init__(self, eventmanager: EventManager, camera_id: int, rtmp_url: str | None = None,
                 recognizer=None, framebuffer: FrameBuffer | None = None, min_frames: int | None = None, *,
                 capture=None, external_inference: bool = False, runtime: CameraRuntime | None = None,
                 tracker=None, monotonic=time.monotonic,
                 poll_s: float = POLL_SECONDS, max_errors: int = MAX_CONSECUTIVE_ERRORS,
                 error_backoff_s: float = ERROR_BACKOFF_S, error_backoff_max_s: float = ERROR_BACKOFF_MAX_S):
        if runtime is None:
            runtime = default_runtime(camera_id, min_frames=3 if min_frames is None else max(1, int(min_frames)))
        if runtime.camera.id != camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {camera_id}")
        if recognizer is None:  # normally the process-wide Detector is handed in (main.py)
            from inference import Detector
            recognizer = Detector()
        self.recognizer = recognizer
        self.camera_id = camera_id
        self.kind = runtime.zonemap.kind
        self.external_inference = bool(external_inference)
        self.framebuffer = framebuffer or FrameBuffer(camera_id=camera_id)
        self.capture = capture
        if self.capture is None and rtmp_url is not None:
            from streaming import RTMPServer
            self.capture = RTMPServer(self.framebuffer, rtmp_url, on_disconnect=self.on_stream_disconnect)
        elif self.capture is not None and getattr(self.capture, "on_disconnect", None) is None:
            self.capture.on_disconnect = self.on_stream_disconnect
        self.rtmp_server = self.capture  # backward-compatible attribute name
        self.eventmanager = eventmanager
        self._confirm_admit = self._supports_admit(eventmanager)
        self.monotonic = monotonic
        self.poll_s = poll_s
        self.tracker = tracker or CameraTracker(camera_id, self.kind)
        self.runtime = runtime
        self.machine = EpisodeMachine(camera_id, runtime.zonemap, runtime.params, runtime.version)
        self._warn(runtime)
        self._pending = None         # (sequence, CameraRuntime) waiting for the loop
        self._config_lock = threading.Lock()
        self._config_done = threading.Condition(self._config_lock)
        self._config_seq = 0         # last requested configuration
        self._config_applied = 0     # last configuration whose swap finished (or failed)
        self._config_ok = True       # outcome of that swap
        self.config_error = None     # why the last reconfiguration failed, if it did
        self._lock = threading.RLock()   # state machine: inference thread vs. stop()
        self._fence_lock = threading.Lock()  # leaf lock: orders _stop.set() with EventManager admission
        self._stats_lock = threading.Lock()  # leaf lock for analysed_fps (never contends with tracker, P1-A06)
        self._has_candidate = threading.Event()  # lock-free burst indicator for InferenceScheduler (P0-A02)
        self._scheduler = None       # attached InferenceScheduler, if any (P1-A06)
        self.thread = threading.Thread(target=self._run, name=f"worker-{camera_id}", daemon=True)
        self._stop = threading.Event()
        self.max_errors = max(1, int(max_errors))
        self.error_backoff_s = error_backoff_s
        self.error_backoff_max_s = error_backoff_max_s
        self.consecutive_errors = 0
        self.last_error = None
        self.fatal = None            # why the loop died, if it did
        self._analysed_times = deque(maxlen=60)
        self.stats = dict(frames=0, analysed=0, repeated=0, stale=0, stale_results=0, alerts=0, refused=0,
                          config_swaps=0, config_failures=0, fenced=0, errors=0, disconnects=0)

    # --- lifecycle --------------------------------------------------------------------

    def start(self):
        if not self.external_inference:
            self.thread.start()
        cap = self.rtmp_server if self.rtmp_server is not None else self.capture
        if cap is not None:
            cap.start()

    def _sync_candidate_flag(self):
        """Publish active-candidate state without requiring callers to acquire ``_lock``."""
        active = bool(self.machine.candidates)
        was = self._has_candidate.is_set()
        if active:
            self._has_candidate.set()
            if not was and self._scheduler is not None:
                notify = getattr(self._scheduler, "notify", None)
                if notify is not None:
                    notify()
        else:
            self._has_candidate.clear()

    @property
    def has_active_candidate(self) -> bool:
        """True while this camera holds at least one unconfirmed N-of-M candidate (QR-02 burst)."""
        return self._has_candidate.is_set()

    def on_stream_disconnect(self, reason: str = "disconnect"):
        """Called by StreamCapture when a live stream drops or stalls: seal active
        windows immediately and let tracker reset on the next stream epoch."""
        with self._lock:
            self.stats["disconnects"] += 1
            self._execute(self.machine.close(self.monotonic()))
            self._sync_candidate_flag()

    @property
    def analysed_fps(self) -> float:
        with self._stats_lock:
            if len(self._analysed_times) < 2:
                return 0.0
            span = self._analysed_times[-1] - self._analysed_times[0]
            return (len(self._analysed_times) - 1) / span if span > 0 else 0.0

    @property
    def fenced(self) -> bool:
        """Stopping: no new alert may be confirmed any more."""
        return self._stop.is_set()

    def fence(self):
        """Immediately forbid new alert confirmations (ordered with EventManager admission)."""
        with self._fence_lock:
            self._stop.set()

    def stop(self, timeout: float = 5.0) -> bool:
        """Stop within ``timeout``: confirmed episodes are sealed (their alerts are
        already on disk), candidates are never promoted. The worker is fenced at once:
        a frame still being analysed raises no alert, even when this returns False."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        self.fence()
        cap_ok = True
        cap = self.rtmp_server if self.rtmp_server is not None else self.capture
        if cap is not None:
            rem = max(0.0, deadline - time.monotonic())
            res = cap.stop(timeout=rem)
            if res is False:
                cap_ok = False
                log.warning("camera %s: capture did not stop within %.2fs (draining)", self.camera_id, rem)
        if self.thread.is_alive() or self.thread.ident is not None:
            self.thread.join(max(0.0, deadline - time.monotonic()))
        if self.thread.is_alive():
            # Wait for a decision already past the fence check to finish, so nothing
            # is confirmed after this returns; the loop seals the episodes itself.
            if self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                self._lock.release()
            log.warning("camera %s: inference still busy at shutdown (fenced, draining)", self.camera_id)
            return False
        closed_ok = self._close(deadline=deadline)
        if not closed_ok:
            log.warning("camera %s: state machine busy at shutdown (fenced, deferred close)", self.camera_id)
        return bool(cap_ok and closed_ok)

    def apply_config(self, runtime: CameraRuntime, wait: float | None = None):
        """Called from the configuration thread; takes effect before the next frame.

        Without ``wait`` it only queues the runtime. With ``wait`` (seconds) it
        returns True once the worker runs under ``runtime``, False if the swap failed
        (the previous version stays in force) or did not happen in time. A worker
        whose loop is not running applies it on the calling thread."""
        if runtime.camera.id != self.camera_id:
            raise ValueError(f"runtime of camera {runtime.camera.id} given to worker {self.camera_id}")
        with self._config_lock:
            self._config_seq += 1
            seq = self._config_seq
            self._pending = (seq, runtime)
        if wait is None:
            return None
        if not self.thread.is_alive() or self._stop.is_set():
            self._apply_pending()
        with self._config_done:
            done = self._config_done.wait_for(lambda: self._config_applied >= seq, max(0.0, wait))
            if not done:
                log.error("camera %s: configuration v%s not applied within %.1fs", self.camera_id,
                          runtime.version, wait)
                return False
            return self._config_ok

    # --- loop ----------------------------------------------------------------------------

    @property
    def healthy(self) -> bool:
        """False once the loop died or keeps failing: never reported as streaming."""
        if self.fatal is not None or self.consecutive_errors >= self.max_errors:
            return False
        sched = self._scheduler
        if sched is not None and not sched.camera_healthy(self.camera_id):
            return False
        started = self.thread.ident is not None
        return not started or self.thread.is_alive() or self._stop.is_set()

    def _run(self):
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
            self._close()

    def step(self) -> float:
        """One iteration of the loop. Returns how long to back off (0: go on). An
        error in one frame (detector, tracker...) never ends the loop silently."""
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
            level = logging.ERROR if self.consecutive_errors < self.max_errors else logging.CRITICAL
            log.log(level, "camera %s: frame failed (%d in a row%s): %s", self.camera_id,
                    self.consecutive_errors, ", unhealthy" if self.consecutive_errors >= self.max_errors else "",
                    self.last_error, exc_info=self.consecutive_errors == 1)
            exponent = min(self.consecutive_errors - 1, 16)
            return min(self.error_backoff_max_s, self.error_backoff_s * 2 ** exponent)
        if self.consecutive_errors:
            log.info("camera %s: inference recovered after %d failed frames", self.camera_id,
                     self.consecutive_errors)
        self.consecutive_errors = 0
        return 0.0

    def tick(self, now: float | None = None):
        """Timers without a new frame: stable exits expire even if the stream stops."""
        with self._lock:
            self._execute(self.machine.tick(self.monotonic() if now is None else now))
            self._sync_candidate_flag()

    def _apply_pending(self):
        with self._config_lock:
            pending, self._pending = self._pending, None
        if pending is None:
            return
        seq, runtime = pending
        ok = True
        try:
            if runtime is not self.runtime:
                with self._lock:
                    try:
                        # Transactional: on an exception the machine is left as it was.
                        decisions = self.machine.reconfigure(runtime.zonemap, runtime.params, runtime.version,
                                                             self.monotonic())
                    except Exception as e:
                        ok = False
                        self.stats["config_failures"] += 1
                        self.config_error = f"{type(e).__name__}: {e}"[:200]
                        log.exception("camera %s: configuration v%s could not be applied, still running v%s",
                                      self.camera_id, runtime.version, self.runtime.version)
                    else:
                        self.runtime = runtime
                        self.config_error = None
                        self.stats["config_swaps"] += 1
                        self._execute(decisions)
                        self._sync_candidate_flag()
                if ok:
                    self._warn(runtime)
                    log.info("camera %s: configuration v%s applied", self.camera_id, runtime.version)
        finally:
            with self._config_done:
                if seq >= self._config_applied:
                    self._config_applied, self._config_ok = seq, ok
                self._config_done.notify_all()

    def _warn(self, runtime):
        if runtime.zonemap.warning:
            log.warning("camera %s: %s", self.camera_id, runtime.zonemap.warning)
        if runtime.camera.zones_error:
            log.warning("camera %s: zone configuration rejected (%s)", self.camera_id, runtime.camera.zones_error)

    def process(self, frame: Frame):
        """One frame. A repeated frame (or a late one of an old epoch) is neither
        analysed nor counted."""
        self._apply_pending()
        self.stats["frames"] += 1
        meta = getattr(frame, "meta", None)
        if meta is not None:
            epoch, frame_id = meta.stream_epoch, meta.frame_id
        else:
            epoch, frame_id = 0, frame.id
        if not self.tracker.accepts(epoch, frame_id):
            self.stats["repeated" if epoch == self.tracker.epoch else "stale"] += 1
            return
        results = self.recognizer.recognize(frame.image)
        self._apply_detections(frame, results, counted_frame=True)

    def consume_detections(self, frame: Frame, results, *, deadline: float | None = None):
        """Post-inference path used by InferenceScheduler (runs off the GPU thread)."""
        self._apply_pending()
        self.stats["frames"] += 1
        meta = getattr(frame, "meta", None)
        epoch, frame_id = (meta.stream_epoch, meta.frame_id) if meta is not None else (0, frame.id)
        if not self.tracker.accepts(epoch, frame_id):
            self.stats["repeated" if epoch == self.tracker.epoch else "stale"] += 1
            return
        self._apply_detections(frame, results, counted_frame=True, deadline=deadline)

    def _apply_detections(self, frame: Frame, results, *, counted_frame=True, deadline: float | None = None):
        meta = getattr(frame, "meta", None)
        if meta is not None:
            epoch, frame_id, now, size = meta.stream_epoch, meta.frame_id, meta.captured_mono, meta.size
        else:
            epoch, frame_id, now = 0, frame.id, self.monotonic()
            h, w = frame.image.shape[:2]
            size = (w, h)
        detections = results if isinstance(results, Detections) else Detections.from_results(results)
        with self._lock:
            # Inference takes time: the stream may have reconnected (new epoch) or the
            # capture been replaced meanwhile. Checked again just before any mutation.
            if not self._admissible(meta, epoch, frame_id, "inference", deadline=deadline):
                return
            result = self.tracker.update(self.camera_id, epoch, frame_id, now, detections, frame.image, size)
            if result is None:
                return
            # ...and once more after the tracker, right before the episodes decide: a
            # reconnection or deadline expiry while tracking must not confirm a stale alert.
            if not self._admissible(meta, epoch, frame_id, "tracking", deadline=deadline):
                return
            self.stats["analysed"] += 1
            with self._stats_lock:
                self._analysed_times.append(now)
            self._execute(self.machine.observe(frame, size, result.tracked, now), deadline=deadline)
            self._sync_candidate_flag()
        # The result belongs to exactly this capture. Reported after the decision,
        # so a recording never sees a hit before its episode does.
        annotate = getattr(self.framebuffer, "annotate", None)
        if annotate is not None and meta is not None:
            objs = [o for o in result.objs if (o.conf or 0) >= ANNOTATE_CONF]
            self._call(annotate, meta, objs)

    def _admissible(self, meta, epoch, frame_id, during, *, deadline: float | None = None) -> bool:
        """The result may still change the episodes: same capture session, stream
        epoch and still within its freshness deadline. Counts and logs discards."""
        if not self._current(meta, epoch):
            self.stats["stale_results"] += 1
            log.info("camera %s: result of frame %s (epoch %s) discarded: capture changed during %s",
                     self.camera_id, frame_id, epoch, during)
            return False
        if deadline is not None and self.monotonic() > deadline:
            self.stats["stale_results"] += 1
            log.info("camera %s: result of frame %s (epoch %s) discarded: deadline expired during %s",
                     self.camera_id, frame_id, epoch, during)
            return False
        return True

    def _current(self, meta, epoch) -> bool:
        """The analysed capture still belongs to the live stream of this worker: same
        capture session (FrameBuffer instance) and same stream epoch."""
        fb = self.framebuffer
        if meta is None:
            return True
        if getattr(meta, "capture", None) != getattr(fb, "capture_id", getattr(meta, "capture", None)):
            return False
        live = getattr(fb, "epoch", epoch)
        return not isinstance(live, int) or live == epoch

    def _execute(self, decisions, *, deadline: float | None = None):
        em = self.eventmanager
        for d in decisions:
            ep = d.episode
            if d.kind == "confirm":
                if self._stop.is_set():
                    # Fenced (camera removed, disabled or shutting down): never a new alert.
                    ep.session = _REFUSED
                    self.stats["fenced"] += 1
                    continue
                if deadline is not None and self.monotonic() > deadline:
                    self.machine.defer_confirm(ep)
                    self.stats["stale_results"] += 1
                    continue
                kwargs = dict(zone_id=ep.zone_id, config_version=ep.version)
                expired_in_admit = [False]
                if self._confirm_admit:
                    def _admit(dl=deadline):
                        if self._stop.is_set():
                            return False
                        if dl is not None and self.monotonic() > dl:
                            expired_in_admit[0] = True
                            return False
                        return True
                    kwargs["admit"] = _admit
                    kwargs["admit_lock"] = self._fence_lock
                session = self._call(em.confirm, self.camera_id, self.framebuffer, list(d.frames), **kwargs)
                accepted = session is not None and not getattr(session, "rejected", False)
                if not accepted and self._stop.is_set():
                    ep.session = _REFUSED
                    self.stats["fenced"] += 1
                elif not accepted and expired_in_admit[0]:
                    self.machine.defer_confirm(ep)
                    self.stats["stale_results"] += 1
                else:
                    ep.session = session if accepted else _REFUSED
                    self.stats["alerts" if accepted else "refused"] += 1
            elif d.kind == "extend":
                if ep.session is not None and ep.session is not _REFUSED:
                    self._call(em.extend, ep.session, d.frames[0])
            elif d.kind == "exit":
                if ep.session is not None and ep.session is not _REFUSED:
                    session, ep.session = ep.session, None
                    self._call(em.finish, session)

    def _close(self, deadline: float | None = None) -> bool:
        if deadline is None:
            with self._lock:
                self._execute(self.machine.close(self.monotonic()))
                self._sync_candidate_flag()
                return True
        # P1-A01: bound BOTH _lock acquisition AND EventManager.finish() inside one deadline,
        # reserving a tiny scheduler wake slack so stop(timeout) stays strictly within budget.
        rem_total = deadline - time.monotonic()
        if rem_total <= 0:
            return False
        slack = min(0.002, 0.05 * rem_total)
        wait_until = deadline - slack
        done = threading.Event()
        ok = [False]

        def _do_close():
            rem_lock = max(0.0, wait_until - time.monotonic())
            if not self._lock.acquire(timeout=rem_lock):
                return
            try:
                self._execute(self.machine.close(self.monotonic()))
                self._sync_candidate_flag()
                ok[0] = True
            except Exception:
                log.exception("camera %s: closing state machine failed", self.camera_id)
            finally:
                self._lock.release()
                done.set()

        th = threading.Thread(target=_do_close, name=f"close-{self.camera_id}", daemon=True)
        th.start()
        return bool(done.wait(timeout=max(0.0, wait_until - time.monotonic())) and ok[0])

    @staticmethod
    def _supports_admit(em) -> bool:
        fn = getattr(em, "confirm", None)
        if fn is None:
            return False
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "admit" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _call(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception:
            log.exception("camera %s: %s failed", self.camera_id, getattr(method, "__name__", method))
            return None

    def metrics(self) -> dict:
        cap = self.rtmp_server if self.rtmp_server is not None else self.capture
        return dict(self.stats, healthy=self.healthy, consecutive_errors=self.consecutive_errors,
                    last_error=self.last_error, fatal=self.fatal, analysed_fps=round(self.analysed_fps, 2),
                    capture=cap.metrics() if cap is not None and hasattr(cap, "metrics") else None,
                    tracker=dict(self.tracker.stats), episodes=self.machine.metrics())


_REFUSED = object()  # confirmation failed: keep the episode, do not re-alert it
