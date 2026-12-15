"""Multicam D5 / QR-02 inference scheduler (3C).

One GPU consumer loop schedules fresh frames across the drone and fixed cameras
by monotonic deadlines, without ever waiting on a slow source or re-voting an
already-analysed frame (P1-12):

* **D5 priority policy:**
  - When the drone stream is active (fresh frame within ``drone_active_window_s``),
    the drone targets ``drone_fps`` (default 12–15 fps), each fixed camera is
    guaranteed at least ``fixed_min_fps`` (1 fps) with baseline ``fixed_base_fps``
    (2 fps), and any fixed camera with an open unconfirmed candidate boosts to
    ``fixed_burst_fps`` (6 fps) so its 3-of-5 window confirms within QR-02.
  - When the drone is inactive, capacity is redistributed across active fixed
    cameras up to ``fixed_idle_fps`` (6–15 fps).
* **Bounded batching (P1-10):**
  - Collects up to ``max_batch`` due cameras (capped by the detector profile) with
    a bounded wait ``<= min(max_batch_wait_s, next_deadline - now)``, so batching
    never delays an individual camera past its deadline.
  - Preserves ``(camera_id, frame, epoch)`` for every slot and splits oversized
    groups automatically.
* **Off-GPU tracking & GMC:**
  - Each camera receives its ``(frame, detections)`` in strict arrival order on a
    bounded per-camera post-inference queue (dropping the oldest pending item if
    tracking/GMC falls behind), so slow 4K GMC never blocks the GPU thread or
    other cameras.
* **Explicit overload & discard accounting:**
  - Records discard causes (stale input age, epoch change, out-of-order, queue
    overflow, camera unregistered), queue wait, per-camera achieved vs target fps,
    and explicit ``overloaded`` / per-camera degradation flags.
"""
import inspect
import logging
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

DRONE_FPS = float(os.environ.get("EDGE_SCHED_DRONE_FPS", "12.0"))
FIXED_BASE_FPS = float(os.environ.get("EDGE_SCHED_FIXED_BASE_FPS", "2.0"))
FIXED_MIN_FPS = float(os.environ.get("EDGE_SCHED_FIXED_MIN_FPS", "1.0"))
FIXED_BURST_FPS = float(os.environ.get("EDGE_SCHED_FIXED_BURST_FPS", "6.0"))
FIXED_IDLE_FPS = float(os.environ.get("EDGE_SCHED_FIXED_IDLE_FPS", "10.0"))
DRONE_ACTIVE_WINDOW_S = float(os.environ.get("EDGE_SCHED_DRONE_ACTIVE_S", "3.0"))
MAX_BATCH_WAIT_S = float(os.environ.get("EDGE_SCHED_BATCH_WAIT_S", "0.008"))
DRONE_MAX_FRAME_AGE_S = float(os.environ.get("EDGE_SCHED_DRONE_MAX_AGE_S", "1.5"))
FIXED_MAX_FRAME_AGE_S = float(os.environ.get("EDGE_SCHED_FIXED_MAX_AGE_S", "2.5"))
POST_QUEUE_SIZE = int(os.environ.get("EDGE_SCHED_POST_QUEUE", "2"))
IDLE_WAIT_S = float(os.environ.get("EDGE_SCHED_IDLE_WAIT_S", "0.2"))
IDLE_POLL_FALLBACK_S = 0.02
TICK_INTERVAL_S = 0.2


@dataclass(frozen=True)
class Policy:
    drone_fps: float = DRONE_FPS
    fixed_base_fps: float = FIXED_BASE_FPS
    fixed_min_fps: float = FIXED_MIN_FPS
    fixed_burst_fps: float = FIXED_BURST_FPS
    fixed_idle_fps: float = FIXED_IDLE_FPS
    drone_active_window_s: float = DRONE_ACTIVE_WINDOW_S
    max_batch_wait_s: float = MAX_BATCH_WAIT_S
    drone_max_age_s: float = DRONE_MAX_FRAME_AGE_S
    fixed_max_age_s: float = FIXED_MAX_FRAME_AGE_S
    post_queue_size: int = POST_QUEUE_SIZE

    def __post_init__(self):
        if self.drone_fps <= 0 or self.fixed_base_fps <= 0 or self.fixed_min_fps <= 0:
            raise ValueError("scheduler target fps must be positive")
        if self.fixed_burst_fps < self.fixed_base_fps:
            raise ValueError("fixed_burst_fps must be >= fixed_base_fps")
        if self.post_queue_size < 1:
            raise ValueError("post_queue_size must be >= 1")


class _CameraSlot:
    """Scheduler state and bounded ordered post-inference queue for one camera."""

    def __init__(self, worker, policy: Policy, now: float, *, start_thread: bool = True):
        self.worker = worker
        self.camera_id = worker.camera_id
        self.kind = getattr(worker, "kind", "fixed")
        self.policy = policy
        self.next_due = now
        self.registered_at = now
        self.first_available_at = None
        self.last_dispatched_at = None
        self.last_completed_at = None
        self.last_dispatched_key = None  # (epoch, frame_id)
        self.last_processed_key = None   # (epoch, frame_id)
        self.target_fps = policy.drone_fps if self.kind == "drone" else policy.fixed_base_fps
        self.bursting = False
        self.active = True
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: deque = deque()
        self._closed = False
        self.post_consecutive_errors = 0
        self.post_fatal = None
        self._accepts_deadline = self._supports_deadline(worker)
        self._samples_analysed: deque = deque(maxlen=120)
        self._queue_wait_ms: deque = deque(maxlen=512)
        self._e2e_ms: deque = deque(maxlen=512)
        self.stats = dict(
            dispatched=0,
            completed=0,
            deadline_misses=0,
            discarded_repeated=0,
            discarded_stale_age=0,
            discarded_stale_epoch=0,
            discarded_out_of_order=0,
            discarded_queue_full=0,
            post_errors=0,
        )
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(
                target=self._post_loop, name=f"post-{self.camera_id}", daemon=True
            )
            self._thread.start()

    @staticmethod
    def _supports_deadline(worker) -> bool:
        fn = getattr(worker, "consume_detections", None)
        if fn is None:
            return False
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "deadline" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def enqueue_result(self, frame, detections, enqueued_mono: float):
        """Hand a GPU result to this camera's ordered tracking/episode worker."""
        with self._cv:
            if self._closed:
                return False
            while len(self._queue) >= self.policy.post_queue_size:
                self._queue.popleft()
                self.stats["discarded_queue_full"] += 1
            self._queue.append((frame, detections, enqueued_mono))
            self._cv.notify_all()
            return True

    def drain_one(self, now: float | None = None, *, block: bool = False, timeout: float = TICK_INTERVAL_S) -> bool:
        """Execute one queued post-inference result in strict order (also CPU-testable)."""
        with self._cv:
            if not self._queue:
                if not block or self._closed:
                    return False
                self._cv.wait(timeout)
                if not self._queue:
                    return False
            frame, detections, enqueued_mono = self._queue.popleft()
        self._deliver(frame, detections, enqueued_mono, now)
        return True

    def _deliver(self, frame, detections, enqueued_mono: float, now: float | None = None):
        mono_fn = getattr(self.worker, "monotonic", time.monotonic)
        t_now = mono_fn() if now is None else now
        meta = getattr(frame, "meta", None)
        max_age = self.policy.drone_max_age_s if self.kind == "drone" else self.policy.fixed_max_age_s
        deadline = None
        if meta is not None:
            key = (meta.stream_epoch, meta.frame_id)
            fb = self.worker.framebuffer
            if getattr(fb, "epoch", meta.stream_epoch) != meta.stream_epoch:
                with self._lock:
                    self.stats["discarded_stale_epoch"] += 1
                return
            deadline = meta.captured_mono + max_age
            if (t_now - meta.captured_mono) > max_age:
                with self._lock:
                    self.stats["discarded_stale_age"] += 1
                return
            with self._lock:
                prev = self.last_processed_key
                if prev is not None and key[0] == prev[0] and key[1] <= prev[1]:
                    self.stats["discarded_out_of_order"] += 1
                    return
                if prev is not None and key[0] < prev[0]:
                    self.stats["discarded_stale_epoch"] += 1
                    return
                self.last_processed_key = key
        try:
            if self._accepts_deadline:
                self.worker.consume_detections(frame, detections, deadline=deadline)
            else:
                self.worker.consume_detections(frame, detections)
        except Exception:
            with self._lock:
                self.stats["post_errors"] += 1
                self.post_consecutive_errors += 1
            log.exception("camera %s: post-inference delivery failed", self.camera_id)
            return
        done_mono = mono_fn() if now is None else now
        with self._lock:
            self.post_consecutive_errors = 0
            self.last_completed_at = done_mono
            self.stats["completed"] += 1
            self._samples_analysed.append(done_mono)
            self._queue_wait_ms.append(max(0.0, (t_now - enqueued_mono) * 1000.0))
            if meta is not None:
                self._e2e_ms.append(max(0.0, (done_mono - meta.captured_mono) * 1000.0))

    def _post_loop(self):
        try:
            while True:
                if not self.drain_one(block=True, timeout=TICK_INTERVAL_S):
                    with self._cv:
                        if self._closed and not self._queue:
                            break
                    try:
                        self.worker.tick()
                    except Exception:
                        log.exception("camera %s: timer tick failed", self.camera_id)
        except BaseException as e:
            with self._lock:
                self.post_fatal = f"{type(e).__name__}: {e}"[:200]
            log.critical("camera %s: post-inference loop died (%s)", self.camera_id, self.post_fatal)
            raise

    def close(self, timeout: float = 2.0) -> bool:
        with self._cv:
            self._closed = True
            self._queue.clear()
            self._cv.notify_all()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def _achieved_fps_locked(self, now: float, window_s: float = 5.0) -> float:
        recent = [t for t in self._samples_analysed if now - t <= window_s]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0

    def achieved_fps(self, now: float, window_s: float = 5.0) -> float:
        with self._lock:
            return self._achieved_fps_locked(now, window_s)

    def post_healthy(self, max_errors: int = 5) -> bool:
        with self._lock:
            if self.post_fatal is not None or self.post_consecutive_errors >= max_errors:
                return False
            if self._thread is not None and self._thread.ident is not None:
                return self._thread.is_alive() or self._closed
            return True

    def is_degraded(self, now: float, max_errors: int = 5) -> bool:
        with self._lock:
            if not self.post_healthy(max_errors):
                return True
            if not self.active or self.target_fps <= 0:
                return False
            achieved = self._achieved_fps_locked(now)
            # Detect starvation even at zero dispatches (P0-A01).
            ref = self.last_dispatched_at if self.last_dispatched_at is not None else self.first_available_at
            if ref is not None:
                waited = now - ref
                if self.kind != "drone":
                    floor_period = 1.0 / self.policy.fixed_min_fps
                    if self.stats["dispatched"] == 0 and waited >= floor_period:
                        return True
                    if waited > max(floor_period * 1.25, 2.0 / max(0.1, self.target_fps)):
                        return True
                else:
                    if self.stats["dispatched"] == 0 and waited >= max(0.5, 2.0 / max(0.1, self.target_fps)):
                        return True
                    if waited > max(0.5, 3.0 / max(0.1, self.target_fps)):
                        return True
            return bool(self.stats["dispatched"] >= 5 and achieved < 0.7 * self.target_fps)

    def metrics(self, now: float, *, max_errors: int = 5) -> dict:
        def pct(vals):
            if not vals:
                return dict(n=0, p50=None, p95=None, max=None)
            arr = np.asarray(vals, dtype=float)
            return dict(n=len(arr), p50=float(np.percentile(arr, 50)),
                        p95=float(np.percentile(arr, 95)), max=float(arr.max()))

        with self._lock:
            achieved = round(self._achieved_fps_locked(now), 2)
            target = round(self.target_fps, 2)
            degraded = self.is_degraded(now, max_errors=max_errors)
            return dict(
                camera_id=self.camera_id,
                kind=self.kind,
                active=self.active,
                bursting=self.bursting,
                target_fps=target,
                achieved_fps=achieved,
                degraded=degraded,
                healthy=self.post_healthy(max_errors),
                post_consecutive_errors=self.post_consecutive_errors,
                last_completed_at=self.last_completed_at,
                queued_post=len(self._queue),
                queue_wait_ms=pct(list(self._queue_wait_ms)),
                e2e_ms=pct(list(self._e2e_ms)),
                **self.stats,
            )


class InferenceScheduler:
    """Single GPU batch scheduler across multiple cameras (D5 / QR-02)."""

    def __init__(
        self,
        detector,
        *,
        policy: Policy | None = None,
        max_batch: int | None = None,
        monotonic=time.monotonic,
        async_post: bool = True,
        max_consecutive_errors: int = 5,
    ):
        self.detector = detector
        self.policy = policy or Policy()
        prof = getattr(detector, "profile", None)
        det_max = getattr(prof, "batch_max", 1) if prof is not None else 1
        self.max_batch = max(1, int(det_max if max_batch is None else min(max_batch, det_max)))
        self.monotonic = monotonic
        self.async_post = bool(async_post)
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._slots: dict[int, _CameraSlot] = {}
        self._draining_slots: dict[int, _CameraSlot] = {}
        self._stop = threading.Event()
        self._thread = None
        self._batch_sizes: deque = deque(maxlen=1024)
        self._batch_ms: deque = deque(maxlen=1024)
        self._est_batch_s = 0.0
        self._idle_wait_s = max(0.01, float(IDLE_WAIT_S))
        self._notify_seq = 0
        self._cam_frame_seq: dict[int, int] = {}
        self._waiting_cams: set[int] = set()
        self._fb_listeners: dict[int, tuple[object, object]] = {}
        self.consecutive_gpu_errors = 0
        self.last_gpu_error = None
        self.last_success_at = None
        self.fatal = None
        self.stats = dict(
            batches=0,
            frames_scheduled=0,
            empty_polls=0,
            gpu_errors=0,
            overloaded_batches=0,
        )

    # --- registration -----------------------------------------------------------------

    def _on_frame(self, camera_id: int, framebuffer) -> None:
        """FrameBuffer arrival hook: wake the GPU loop immediately if this camera is due-and-empty."""
        with self._wake:
            # set_frame snapshots callbacks before releasing the buffer lock.
            listener = self._fb_listeners.get(camera_id)
            if listener is None or listener[0] is not framebuffer:
                return
            self._cam_frame_seq[camera_id] += 1
            if camera_id in self._waiting_cams:
                self._wake.notify_all()

    @staticmethod
    def _detach_listener(fb, cb) -> None:
        rem = getattr(fb, "remove_frame_listener", None)
        if callable(rem):
            try:
                rem(cb)
            except Exception:
                log.exception("scheduler: detaching frame listener failed")

    def register(self, worker) -> None:
        now = self.monotonic()
        cid = worker.camera_id
        fb = getattr(worker, "framebuffer", None)
        add_fn = getattr(fb, "add_frame_listener", None)
        cb = (lambda: self._on_frame(cid, fb)) if callable(add_fn) else None
        old_listener = None
        try:
            if cb is not None:
                add_fn(cb)
            with self._wake:
                if self._stop.is_set():
                    return
                old = self._slots.pop(cid, None)
                old_listener = self._fb_listeners.pop(cid, None)
                if old is not None:
                    if getattr(old.worker, "_scheduler", None) is self:
                        old.worker._scheduler = None
                    old.close(timeout=1.0)
                slot = _CameraSlot(worker, self.policy, now, start_thread=self.async_post)
                slot._has_frame_listener = cb is not None
                self._slots[cid] = slot
                self._cam_frame_seq[cid] = 0
                if cb is not None:
                    self._fb_listeners[cid] = (fb, cb)
                    cb = None  # ownership transferred to the registered slot
                if hasattr(worker, "_scheduler"):
                    worker._scheduler = self
                self._notify_seq += 1
                self._wake.notify_all()
        finally:
            if cb is not None:
                self._detach_listener(fb, cb)
            if old_listener is not None:
                self._detach_listener(*old_listener)

    def unregister(self, camera_id: int, timeout: float = 2.0) -> bool:
        with self._wake:
            slot = self._slots.pop(camera_id, None) or self._draining_slots.get(camera_id)
            listener = self._fb_listeners.pop(camera_id, None)
            self._waiting_cams.discard(camera_id)
            self._cam_frame_seq.pop(camera_id, None)
            if slot is not None:
                self._draining_slots[camera_id] = slot
            self._notify_seq += 1
            self._wake.notify_all()
        if listener is not None:
            self._detach_listener(*listener)
        if slot is not None:
            if getattr(slot.worker, "_scheduler", None) is self:
                slot.worker._scheduler = None
            closed = slot.close(timeout=max(0.0, float(timeout)))
            if closed:
                with self._lock:
                    if self._draining_slots.get(camera_id) is slot:
                        self._draining_slots.pop(camera_id, None)
            return closed
        return True

    def notify(self) -> None:
        """Wake the GPU scheduling loop immediately (e.g. when a candidate starts bursting)."""
        with self._wake:
            self._notify_seq += 1
            self._wake.notify_all()

    @property
    def consumer_healthy(self) -> bool:
        if self.fatal is not None or self.consecutive_gpu_errors >= self.max_consecutive_errors:
            return False
        if self._thread is not None and self._thread.ident is not None:
            return self._thread.is_alive() or self._stop.is_set()
        return True

    def camera_healthy(self, camera_id: int) -> bool:
        if not self.consumer_healthy:
            return False
        with self._lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            return True
        return slot.post_healthy(self.max_consecutive_errors)

    def camera_degraded(self, camera_id: int) -> bool:
        if not self.consumer_healthy:
            return True
        now = self.monotonic()
        with self._lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            return False
        return slot.is_degraded(now, self.max_consecutive_errors)

    @property
    def degraded(self) -> bool:
        if not self.consumer_healthy:
            return True
        now = self.monotonic()
        with self._lock:
            slots = list(self._slots.values())
        return any(s.is_degraded(now, self.max_consecutive_errors) for s in slots)

    def camera_ids(self) -> list[int]:
        with self._lock:
            return sorted(self._slots)

    # --- lifecycle --------------------------------------------------------------------

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scheduler-gpu", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        ok = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(max(0.0, deadline - time.monotonic()))
            ok &= not self._thread.is_alive()
        with self._wake:
            slots = list(self._slots.values()) + list(self._draining_slots.values())
            listeners = list(self._fb_listeners.values())
            self._slots.clear()
            self._draining_slots.clear()
            self._fb_listeners.clear()
            self._waiting_cams.clear()
            self._cam_frame_seq.clear()
        for fb, cb in listeners:
            self._detach_listener(fb, cb)
        for slot in slots:
            if getattr(slot.worker, "_scheduler", None) is self:
                slot.worker._scheduler = None
            rem = max(0.0, deadline - time.monotonic())
            ok &= slot.close(timeout=rem)
        return ok

    # --- D5 policy & scheduling -------------------------------------------------------

    def _is_camera_active(self, slot: _CameraSlot, now: float) -> bool:
        fb = slot.worker.framebuffer
        last = getattr(fb, "last_frame_at", None)
        if last is None:
            return False
        window = self.policy.drone_active_window_s if slot.kind == "drone" else max(
            self.policy.drone_active_window_s, self.policy.fixed_max_age_s * 2
        )
        return (now - last) <= window

    def _update_targets(self, slots: list[_CameraSlot], now: float) -> tuple[bool, list[_CameraSlot]]:
        drone_active = any(s.kind == "drone" and self._is_camera_active(s, now) for s in slots)
        active_fixed = [s for s in slots if s.kind != "drone" and self._is_camera_active(s, now)]
        n_fixed = max(1, len(active_fixed))
        for s in slots:
            s.active = self._is_camera_active(s, now)
            if s.active and s.first_available_at is None:
                s.first_available_at = now
            elif not s.active and s.last_dispatched_at is None:
                s.first_available_at = None
            prev_target = s.target_fps
            bursting = bool(getattr(s.worker, "has_active_candidate", False))
            s.bursting = bursting
            if s.kind == "drone":
                s.target_fps = self.policy.drone_fps
            elif drone_active:
                s.target_fps = self.policy.fixed_burst_fps if bursting else self.policy.fixed_base_fps
            else:
                # Drone inactive: redistribute capacity across active fixed cameras (6–15 fps).
                per_cam = min(15.0, max(6.0, self.policy.fixed_idle_fps))
                if n_fixed > 1:
                    per_cam = max(self.policy.fixed_base_fps, min(per_cam, 15.0 / n_fixed if self.max_batch == 1 else per_cam))
                s.target_fps = max(self.policy.fixed_burst_fps if bursting else self.policy.fixed_base_fps, per_cam)
            # P0-06: when a fixed camera ramps up (e.g. enters burst on first hit), pull its
            # deadline forward immediately instead of waiting for the previous basal turn.
            if s.target_fps > prev_target:
                new_period = 1.0 / max(0.1, s.target_fps)
                base_t = s.last_dispatched_at if s.last_dispatched_at is not None else now
                s.next_due = min(s.next_due, base_t + new_period)
        return drone_active, slots

    def _priority_key(self, slot: _CameraSlot, now: float, drone_active: bool):
        """Lower tuple = scheduled first. Guarantees >= fixed_min_fps starvation floor
        (including before the first dispatch, P0-A01), then drone freshness & bursting
        fixed cameras, then earliest deadline."""
        min_period = 1.0 / self.policy.fixed_min_fps
        est_s = self._est_batch_s
        reserve_margin = min(0.15 * min_period, max(est_s, 0.1 * min_period))
        ref = slot.last_dispatched_at
        if ref is None:
            ref = slot.first_available_at if slot.first_available_at is not None else slot.registered_at
        starving_fixed = (
            slot.kind != "drone"
            and ref is not None
            and (now - ref) >= max(0.0, min_period - reserve_margin - 1e-6)
        )
        tier = 0 if starving_fixed else (
            1 if (slot.kind == "drone" and drone_active) else (
                2 if slot.bursting else 3
            )
        )
        overdue = now - slot.next_due
        return (tier, -overdue, slot.camera_id)

    def _pull_fresh(self, slot: _CameraSlot, now: float):
        """Pop the newest fresh, non-repeated, non-stale frame from ``slot`` without blocking."""
        fb = slot.worker.framebuffer
        try:
            frame = fb.get_frame(timeout=0)
        except queue.Empty:
            return None
        meta = getattr(frame, "meta", None)
        if meta is not None:
            key = (meta.stream_epoch, meta.frame_id)
            if slot.last_dispatched_key == key:
                slot.stats["discarded_repeated"] += 1
                return None
            if slot.last_dispatched_key is not None and key[0] == slot.last_dispatched_key[0] and key[1] < slot.last_dispatched_key[1]:
                slot.stats["discarded_out_of_order"] += 1
                return None
            max_age = self.policy.drone_max_age_s if slot.kind == "drone" else self.policy.fixed_max_age_s
            if (now - meta.captured_mono) > max_age:
                slot.stats["discarded_stale_age"] += 1
                return None
            slot.last_dispatched_key = key
        return frame

    def step_once(self, now: float | None = None) -> int:
        """Select due cameras, run at most one GPU batch, and dispatch results.
        Returns number of frames inferred (0 if nothing was due/available)."""
        t_now = self.monotonic() if now is None else now
        with self._lock:
            slots = list(self._slots.values())
        if not slots:
            return 0
        drone_active, slots = self._update_targets(slots, t_now)
        due = [s for s in slots if t_now >= s.next_due]
        if not due:
            return 0
        if len(due) > 1:
            due.sort(key=lambda s: self._priority_key(s, t_now, drone_active))

        chosen: list[tuple[_CameraSlot, object]] = []
        for s in due:
            if len(chosen) >= self.max_batch:
                break
            frame = self._pull_fresh(s, t_now)
            if frame is None:
                continue
            period = 1.0 / max(0.1, s.target_fps)
            if t_now - s.next_due > period:
                s.stats["deadline_misses"] += 1
                s.next_due = t_now + period
            else:
                s.next_due = max(t_now + 0.001, s.next_due + period)
            s.last_dispatched_at = t_now
            s.stats["dispatched"] += 1
            chosen.append((s, frame))

        if not chosen:
            self.stats["empty_polls"] += 1
            return 0

        # If more cameras were due and had frames than max_batch could fit, note overload
        if len(due) > self.max_batch and len(chosen) == self.max_batch:
            self.stats["overloaded_batches"] += 1

        t_gpu = time.perf_counter()
        try:
            dets_list = self.detector.predict_batch([f.image for _, f in chosen])
        except Exception as e:
            self.stats["gpu_errors"] += 1
            self.consecutive_gpu_errors += 1
            self.last_gpu_error = f"{type(e).__name__}: {e}"[:200]
            level = logging.CRITICAL if self.consecutive_gpu_errors >= self.max_consecutive_errors else logging.ERROR
            log.log(level, "scheduler: detector.predict_batch failed (%d in a row) for batch of %d: %s",
                    self.consecutive_gpu_errors, len(chosen), self.last_gpu_error,
                    exc_info=self.consecutive_gpu_errors == 1)
            return 0
        batch_ms = (time.perf_counter() - t_gpu) * 1000.0
        enq_mono = self.monotonic() if now is None else now
        if self.consecutive_gpu_errors:
            log.info("scheduler: GPU inference recovered after %d consecutive errors", self.consecutive_gpu_errors)
        self.consecutive_gpu_errors = 0
        self.last_gpu_error = None
        self.last_success_at = enq_mono
        with self._lock:
            self.stats["batches"] += 1
            self.stats["frames_scheduled"] += len(chosen)
            self._batch_sizes.append(len(chosen))
            self._batch_ms.append(batch_ms)
        self._est_batch_s = float(np.percentile(self._batch_ms, 50)) / 1000.0

        for (slot, frame), dets in zip(chosen, dets_list):
            if self.async_post:
                slot.enqueue_result(frame, dets, enq_mono)
            else:
                slot._deliver(frame, dets, enq_mono, now=enq_mono)
        return len(chosen)

    def _next_wait_plan(self, now: float) -> tuple[float, set[int]]:
        """Compute sleep duration and due-but-empty camera IDs after an empty poll."""
        with self._lock:
            slots = list(self._slots.values())
        if not slots:
            return self._idle_wait_s, set()
        waiting_cams: set[int] = set()
        future_waits: list[float] = []
        all_have_listener = True
        for s in slots:
            wait = s.next_due - now
            if wait <= 0:
                waiting_cams.add(s.camera_id)
                if not getattr(s, "_has_frame_listener", False):
                    all_have_listener = False
            else:
                future_waits.append(wait)
        cap = self._idle_wait_s if (not waiting_cams or all_have_listener) else IDLE_POLL_FALLBACK_S
        if future_waits:
            return min(cap, min(future_waits)), waiting_cams
        # All cameras are due-but-empty: sleep calmly until a frame arrives (instant wakeup via
        # FrameBuffer listener) or the bounded fallback timeout expires.
        return cap, waiting_cams

    def _next_wait(self, now: float) -> float:
        delay, _ = self._next_wait_plan(now)
        return delay

    def _run(self):
        try:
            while not self._stop.is_set():
                with self._wake:
                    notify_before = self._notify_seq
                    seq_before = dict(self._cam_frame_seq)
                now = self.monotonic()
                ran = self.step_once(now)
                if ran == 0:
                    # Only cameras due at the poll were checked for frames. A
                    # deadline crossed since then needs a new poll, not a callback.
                    delay, waiting_cams = self._next_wait_plan(now)
                    with self._wake:
                        if self._stop.is_set():
                            break
                        if self._notify_seq != notify_before:
                            continue
                        if any(self._cam_frame_seq.get(cid, 0) != seq_before.get(cid, 0)
                               for cid in waiting_cams):
                            continue
                        delay -= self.monotonic() - now
                        if delay <= 0:
                            continue
                        self._waiting_cams = waiting_cams
                        try:
                            self._wake.wait(timeout=max(0.002, delay))
                        finally:
                            self._waiting_cams = set()
        except BaseException as e:
            self.fatal = f"{type(e).__name__}: {e}"[:200]
            log.critical("scheduler: GPU consumer loop died (%s)", self.fatal)
            raise

    def metrics(self) -> dict:
        now = self.monotonic()
        with self._lock:
            slots = sorted(self._slots.items())
            sizes, durations = list(self._batch_sizes), list(self._batch_ms)
            stats = self.stats.copy()
        cams = {cid: s.metrics(now, max_errors=self.max_consecutive_errors) for cid, s in slots}
        healthy = self.consumer_healthy
        overloaded = (not healthy) or any(c["degraded"] for c in cams.values())
        avg_batch = round(float(np.mean(sizes)), 2) if sizes else 0.0
        p50_ms = round(float(np.percentile(durations, 50)), 2) if durations else None
        p95_ms = round(float(np.percentile(durations, 95)), 2) if durations else None
        return dict(
            max_batch=self.max_batch,
            avg_batch=avg_batch,
            batch_p50_ms=p50_ms,
            batch_p95_ms=p95_ms,
            healthy=healthy,
            degraded=overloaded,
            overloaded=overloaded,
            consecutive_gpu_errors=self.consecutive_gpu_errors,
            last_gpu_error=self.last_gpu_error,
            last_success_at=self.last_success_at,
            fatal=self.fatal,
            cameras=cams,
            **stats,
        )
