"""Single-loop D5 / QR-02 multicam GPU batch scheduler."""
import logging
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

log = logging.getLogger(__name__)

DRONE_FPS = float(os.environ.get("EDGE_SCHED_DRONE_FPS", "12.0"))
FIXED_BASE_FPS = float(os.environ.get("EDGE_SCHED_FIXED_BASE_FPS", "2.0"))
FIXED_MIN_FPS = float(os.environ.get("EDGE_SCHED_FIXED_MIN_FPS", "1.0"))
FIXED_BURST_FPS = float(os.environ.get("EDGE_SCHED_FIXED_BURST_FPS", "6.0"))
FIXED_IDLE_FPS = float(os.environ.get("EDGE_SCHED_FIXED_IDLE_FPS", "10.0"))
DRONE_ACTIVE_WINDOW_S = float(os.environ.get("EDGE_SCHED_DRONE_ACTIVE_S", "3.0"))
MAX_FRAME_AGE_S = float(os.environ.get("EDGE_SCHED_MAX_AGE_S", "2.0"))


@dataclass(frozen=True)
class Policy:
    drone_fps: float = DRONE_FPS
    fixed_base_fps: float = FIXED_BASE_FPS
    fixed_min_fps: float = FIXED_MIN_FPS
    fixed_burst_fps: float = FIXED_BURST_FPS
    fixed_idle_fps: float = FIXED_IDLE_FPS
    drone_active_window_s: float = DRONE_ACTIVE_WINDOW_S
    max_frame_age_s: float = MAX_FRAME_AGE_S

    def __post_init__(self):
        if self.drone_fps <= 0 or self.fixed_base_fps <= 0 or self.fixed_min_fps <= 0:
            raise ValueError("scheduler target fps must be positive")
        if self.fixed_burst_fps < self.fixed_base_fps:
            raise ValueError("fixed_burst_fps must be >= fixed_base_fps")


class _Slot:
    def __init__(self, worker, policy: Policy, now: float):
        self.worker = worker
        self.camera_id = worker.camera_id
        self.kind = getattr(worker, "kind", "fixed")
        self.next_due = now
        self.registered_at = now
        self.last_dispatched_at: float | None = None
        self.last_key: tuple[int, int] | None = None
        self.target_fps = policy.drone_fps if self.kind == "drone" else policy.fixed_base_fps
        self.bursting = False
        self.samples: deque = deque(maxlen=60)
        self.dispatched = 0
        self.discarded = 0

    def achieved_fps(self, now: float, window_s: float = 5.0) -> float:
        recent = [t for t in self.samples if now - t <= window_s]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0


class InferenceScheduler:
    """Schedules fresh camera frames onto one shared batch detector following D5 priority."""

    def __init__(self, detector, *, policy: Policy | None = None, max_batch: int | None = None,
                 monotonic=time.monotonic, max_consecutive_errors: int = 5):
        self.detector = detector
        self.policy = policy or Policy()
        det_max = getattr(detector, "batch_max", 1)
        self.max_batch = max(1, int(det_max if max_batch is None else min(max_batch, det_max)))
        self.monotonic = monotonic
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._slots: dict[int, _Slot] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.consecutive_gpu_errors = 0
        self.last_gpu_error: str | None = None
        self.last_success_at: float | None = None
        self.fatal: str | None = None
        self.stats = dict(batches=0, frames_scheduled=0, gpu_errors=0)

    def register(self, worker) -> None:
        with self._wake:
            if self._stop.is_set():
                return
            self._slots[worker.camera_id] = _Slot(worker, self.policy, self.monotonic())
            if hasattr(worker, "_scheduler"):
                worker._scheduler = self
            self._wake.notify_all()

    def unregister(self, camera_id: int, timeout: float = 2.0) -> bool:
        with self._wake:
            slot = self._slots.pop(camera_id, None)
            if slot is not None and getattr(slot.worker, "_scheduler", None) is self:
                slot.worker._scheduler = None
            self._wake.notify_all()
        return True

    def notify(self) -> None:
        with self._wake:
            self._wake.notify_all()

    def camera_ids(self) -> list[int]:
        with self._lock:
            return sorted(self._slots)

    @property
    def consumer_healthy(self) -> bool:
        if self.fatal is not None or self.consecutive_gpu_errors >= self.max_consecutive_errors:
            return False
        if self._thread is not None and self._thread.ident is not None:
            return self._thread.is_alive() or self._stop.is_set()
        return True

    def camera_healthy(self, camera_id: int) -> bool:
        return self.consumer_healthy

    @property
    def degraded(self) -> bool:
        return not self.consumer_healthy

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scheduler-gpu", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> bool:
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        ok = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(max(0.0, float(timeout)))
            ok = not self._thread.is_alive()
        with self._wake:
            for slot in self._slots.values():
                if getattr(slot.worker, "_scheduler", None) is self:
                    slot.worker._scheduler = None
            self._slots.clear()
        return ok

    def _drone_active(self, slots: list[_Slot], now: float) -> bool:
        for s in slots:
            if s.kind == "drone":
                last = getattr(s.worker.framebuffer, "last_frame_at", None)
                if last is not None and (now - last) <= self.policy.drone_active_window_s:
                    return True
        return False

    def _update_targets(self, slots: list[_Slot], now: float) -> bool:
        drone_active = self._drone_active(slots, now)
        p = self.policy
        for s in slots:
            prev = s.target_fps
            s.bursting = bool(getattr(s.worker, "has_active_candidate", False))
            if s.kind == "drone":
                s.target_fps = p.drone_fps
            elif drone_active:
                s.target_fps = p.fixed_burst_fps if s.bursting else p.fixed_base_fps
            else:
                s.target_fps = p.fixed_idle_fps
            if s.target_fps > prev:
                base = s.last_dispatched_at if s.last_dispatched_at is not None else now
                s.next_due = min(s.next_due, base + 1.0 / s.target_fps)
        return drone_active

    def _priority(self, slot: _Slot, now: float, drone_active: bool) -> tuple:
        min_period = 1.0 / self.policy.fixed_min_fps
        ref = slot.last_dispatched_at if slot.last_dispatched_at is not None else slot.registered_at
        starving = slot.kind != "drone" and (now - ref) >= (min_period - 1e-6)
        tier = 0 if starving else (1 if (slot.kind == "drone" and drone_active) else (2 if slot.bursting else 3))
        return (tier, -(now - slot.next_due), slot.camera_id)

    def _pull_fresh(self, slot: _Slot, now: float):
        try:
            frame = slot.worker.framebuffer.get_frame(timeout=0)
        except queue.Empty:
            return None
        meta = getattr(frame, "meta", None)
        if meta is not None:
            key = (meta.stream_epoch, meta.frame_id)
            if slot.last_key is not None and key[0] == slot.last_key[0] and key[1] <= slot.last_key[1]:
                slot.discarded += 1
                return None
            if (now - meta.captured_mono) > self.policy.max_frame_age_s:
                slot.discarded += 1
                return None
            slot.last_key = key
        return frame

    def step_once(self, now: float | None = None) -> int:
        t_now = self.monotonic() if now is None else float(now)
        with self._lock:
            slots = list(self._slots.values())
        if not slots:
            return 0
        drone_active = self._update_targets(slots, t_now)
        due = [s for s in slots if t_now >= s.next_due]
        if not due:
            for s in slots:
                s.worker.tick(t_now)
            return 0
        due.sort(key=lambda s: self._priority(s, t_now, drone_active))

        chosen = []
        for s in due:
            if len(chosen) >= self.max_batch:
                break
            frame = self._pull_fresh(s, t_now)
            if frame is None:
                continue
            period = 1.0 / max(0.1, s.target_fps)
            s.next_due = (t_now + period) if (t_now - s.next_due > period) else max(t_now + 0.001, s.next_due + period)
            s.last_dispatched_at = t_now
            s.dispatched += 1
            chosen.append((s, frame))
        if not chosen:
            for s in slots:
                s.worker.tick(t_now)
            return 0

        try:
            dets_list = self.detector.predict_batch([f.image for _, f in chosen])
        except Exception as e:
            self.stats["gpu_errors"] += 1
            self.consecutive_gpu_errors += 1
            self.last_gpu_error = f"{type(e).__name__}: {e}"[:200]
            log.error("scheduler: predict_batch failed (%d in a row): %s", self.consecutive_gpu_errors, self.last_gpu_error)
            return 0

        done = self.monotonic() if now is None else t_now
        self.consecutive_gpu_errors, self.last_gpu_error, self.last_success_at = 0, None, done
        self.stats["batches"] += 1
        self.stats["frames_scheduled"] += len(chosen)
        for (slot, frame), dets in zip(chosen, dets_list):
            slot.samples.append(done)
            try:
                slot.worker.consume_detections(frame, dets)
            except Exception:
                log.exception("camera %s: consume_detections failed", slot.camera_id)
        return len(chosen)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                now = self.monotonic()
                if self.step_once(now) > 0:
                    continue
                with self._wake:
                    if self._stop.is_set():
                        return
                    waits = [max(0.0, s.next_due - now) for s in self._slots.values()]
                    delay = min(0.05, min(waits)) if waits else 0.05
                    self._wake.wait(timeout=max(0.002, delay))
        except BaseException as e:
            self.fatal = f"{type(e).__name__}: {e}"[:200]
            log.critical("scheduler: GPU loop died (%s)", self.fatal)
            raise

    def metrics(self) -> dict:
        now = self.monotonic()
        with self._lock:
            cams = {
                cid: dict(target_fps=round(s.target_fps, 2), achieved_fps=round(s.achieved_fps(now), 2),
                          bursting=s.bursting, dispatched=s.dispatched, discarded=s.discarded, degraded=False)
                for cid, s in sorted(self._slots.items())
            }
        healthy = self.consumer_healthy
        return dict(max_batch=self.max_batch, healthy=healthy, degraded=not healthy, overloaded=not healthy,
                    consecutive_gpu_errors=self.consecutive_gpu_errors, last_success_at=self.last_success_at,
                    cameras=cams, **self.stats)
