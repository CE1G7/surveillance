"""Reconciles the running camera workers with each applied configuration.

* The drone stream is filed under :func:`config.select_drone` (``CAMERA_ID``
  override or the only enabled drone). No drone, an ambiguous choice or an unusable
  override means *no* drone worker: frames are never attributed to a guessed id.
* A new camera starts a worker; a removed or disabled one is stopped, which seals
  its confirmed episodes without promoting candidates and leaves every alert and
  clip already persisted in the event buffer untouched. Stopping fences the worker
  at once (no new alert). A worker that does not stop in time is kept *draining*:
  the configuration is not confirmed, no replacement is started for that camera,
  and the stop is retried on the next application until it succeeds.
* A different source (kind or URL) restarts the worker: new capture, new tracker,
  no hit of the old source carried over. Zones and detection parameters are
  handed to the running worker, which swaps them in between frames.
* The heartbeat's camera map is replaced as a whole after every reconciliation.
* :meth:`CameraSupervisor.apply` returns ``False`` when a required worker could not
  be created, started or reconfigured (its reconfiguration raised, was rolled back
  or did not take effect within ``apply_timeout``), or a worker to remove has not
  stopped yet: the heartbeat then keeps reporting the previous applied version,
  stays degraded and retries. A source this build cannot serve (the factory returns
  None) is a reported problem, not a failure to retry.
"""
import logging
import threading
import time

from config import ConfigError, EdgeConfig, select_drone
from worker import runtime_for

log = logging.getLogger(__name__)

DRONE_STREAM = "drone-stream"
RTSP = "rtsp"


class CameraSupervisor:
    def __init__(self, factory, heartbeat=None, *, override: int | None = None, serve_fixed: bool = False,
                 scheduler=None, stop_timeout: float = 2.0, apply_timeout: float = 5.0):
        """``factory(runtime, source)`` returns an unstarted worker, or None when the
        source cannot be served by this edge."""
        self.factory = factory
        self.heartbeat = heartbeat
        self.override = override
        self.serve_fixed = serve_fixed
        self.scheduler = scheduler
        self.stop_timeout = stop_timeout
        self.apply_timeout = apply_timeout
        self.workers = {}   # camera id -> worker
        self.draining = {}  # camera id -> fenced worker whose stop() did not finish yet
        self._starting = set()  # workers mid-creation/start so fence_all() never misses them (P1-A03)
        self.sources = {}   # camera id -> source spec it was started with
        self.drone_id = None
        self.problems = []  # why something is not served (degraded state)
        self.applied_version = None
        self.closed = False
        self._closing = threading.Event()
        self._fence_lock = threading.Lock()  # leaf lock ordering fence_all() with worker registration
        self._lock = threading.Lock()

    def desired(self, config: EdgeConfig) -> dict:
        problems = []
        want = {}
        try:
            self.drone_id = select_drone(config, self.override)
        except ConfigError as e:
            self.drone_id = None
            problems.append(str(e))
            log.error("drone stream not attributed: %s", e)
        if self.drone_id is None and not problems:
            problems.append(f"no enabled drone in configuration v{config.version}")
        if self.drone_id is not None:
            want[self.drone_id] = (DRONE_STREAM, config.camera(self.drone_id).kind)
        for cam in config.cameras.values():
            if cam.kind == "fixed" and cam.enabled and cam.id not in want:
                if self.serve_fixed:
                    want[cam.id] = (RTSP, cam.kind, cam.rtsp_url)
                else:
                    problems.append(f"fixed camera {cam.id} not served (RTSP ingestion disabled)")
        self.problems = problems
        return want

    def apply(self, config: EdgeConfig) -> bool:
        """Reconcile the workers with ``config``. True only if every required worker
        runs under it; on False the caller keeps the previous applied version."""
        with self._lock:
            if self.closed or self._closing.is_set():
                return True  # shutting down: a late configuration starts nothing
            want = self.desired(config)
            failed = []
            for cid in list(self.draining):  # stops that did not finish before: retried first
                self._drain(cid)
            for cid in list(self.workers):
                if cid not in want or want[cid] != self.sources[cid]:
                    why = "removed or disabled" if cid not in want else "source changed"
                    self._stop(cid, why)
            for cid in self.draining:
                failed.append(cid)
                self.problems.append(f"camera {cid}: previous worker still stopping")
            for cid, source in want.items():
                if self._closing.is_set() or self.closed:
                    break
                if cid in self.draining:
                    continue  # never two workers of one camera: started once the old one stopped
                try:
                    runtime = runtime_for(config, cid)
                    worker = self.workers.get(cid)
                    if worker is not None:
                        if worker.apply_config(runtime, wait=self.apply_timeout) is False:
                            raise RuntimeError(f"configuration v{config.version} not applied by the worker")
                        continue
                    worker = self.factory(runtime, source)
                except Exception:
                    log.exception("camera %s: worker could not be created or reconfigured", cid)
                    failed.append(cid)
                    self.problems.append(f"camera {cid} failed under configuration v{config.version}")
                    continue
                if worker is None:
                    self.problems.append(f"camera {cid} not served")
                    continue
                # P1-A03: register into _starting under _fence_lock before start(), aborting if
                # fence_all()/stop_all() started concurrently while factory() was executing.
                with self._fence_lock:
                    if self._closing.is_set() or self.closed:
                        self._fence_worker(cid, worker)
                        break
                    self._starting.add(worker)
                started_ok = False
                try:
                    worker.start()
                    started_ok = True
                except Exception:
                    log.exception("camera %s: worker could not be started", cid)
                    failed.append(cid)
                    self.problems.append(f"camera {cid} failed to start")
                    try:
                        worker.stop(timeout=self.stop_timeout)
                    except Exception:
                        log.exception("camera %s: stopping the failed worker failed", cid)
                    continue
                finally:
                    if not started_ok:
                        with self._fence_lock:
                            self._starting.discard(worker)
                with self._fence_lock:
                    self._starting.discard(worker)
                    if self._closing.is_set() or self.closed:
                        self._fence_worker(cid, worker)
                        self.draining[cid] = worker
                        closing_now = True
                    else:
                        self.workers[cid], self.sources[cid] = worker, source
                        closing_now = False
                if closing_now:
                    try:
                        if worker.stop(timeout=min(0.2, self.stop_timeout)) is not False:
                            with self._fence_lock:
                                if self.draining.get(cid) is worker:
                                    del self.draining[cid]
                    except Exception:
                        log.exception("camera %s: stopping worker created during shutdown failed", cid)
                    break
                if self.scheduler is not None:
                    self.scheduler.register(worker)
                log.info("camera %s: worker started (%s, configuration v%s)", cid, source[0], config.version)
            self._publish()
            if failed:
                log.error("configuration v%s not fully applied: cameras %s failed", config.version, failed)
                return False
            self.applied_version = config.version
            return True

    @staticmethod
    def _fence_worker(cid, worker):
        fence = getattr(worker, "fence", None)
        if fence is not None:
            try:
                fence()
            except Exception:
                log.exception("camera %s: fencing worker failed", cid)

    def fence_all(self):
        """Immediately close admission across all active, starting and draining workers
        without blocking on ``_lock`` (called first on shutdown, P1-A03)."""
        with self._fence_lock:
            self._closing.set()
            self.closed = True
            targets = (
                list(self.workers.items())
                + list(self.draining.items())
                + [(getattr(w, "camera_id", None), w) for w in self._starting]
            )
        for cid, worker in targets:
            self._fence_worker(cid, worker)

    def _stop(self, cid, why):
        worker = self.workers.pop(cid)
        self.sources.pop(cid, None)
        # P1-A03: fence immediately BEFORE unregistering or waiting on any thread.
        fence = getattr(worker, "fence", None)
        if fence is not None:
            try:
                fence()
            except Exception:
                log.exception("camera %s: fencing worker failed", cid)
        log.info("camera %s: stopping worker (%s)", cid, why)
        self.draining[cid] = worker
        self._drain(cid)

    def _drain(self, cid) -> bool:
        """Stop a fenced worker. True once both scheduler post-loop and worker capture
        really stopped; otherwise it stays in ``draining`` and config is not confirmed."""
        worker = self.draining[cid]
        fence = getattr(worker, "fence", None)
        if fence is not None:
            try:
                fence()
            except Exception:
                log.exception("camera %s: fencing worker failed", cid)
        deadline = time.monotonic() + max(0.0, float(self.stop_timeout))
        unreg_ok = True
        if self.scheduler is not None:
            try:
                unreg_ok = self.scheduler.unregister(cid, timeout=max(0.0, deadline - time.monotonic())) is not False
            except Exception:
                log.exception("camera %s: unregistering from scheduler failed", cid)
                unreg_ok = False
        try:
            worker_ok = worker.stop(timeout=max(0.0, deadline - time.monotonic())) is not False
        except Exception:
            log.exception("camera %s: stopping the worker failed", cid)
            worker_ok = False
        stopped = bool(unreg_ok and worker_ok)
        if stopped:
            del self.draining[cid]
            log.info("camera %s: worker stopped", cid)
        else:
            log.error("camera %s: worker not stopped within %.1fs (fenced, retried)", cid, self.stop_timeout)
        return stopped

    def _publish(self):
        if self.heartbeat is not None:
            self.heartbeat.cameras = {cid: w.framebuffer for cid, w in self.workers.items()}
            self.heartbeat.workers = dict(self.workers)

    def stop_all(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        # 1) Fence every active/starting/draining worker immediately without waiting on _lock.
        self.fence_all()
        ok = True
        rem = max(0.0, deadline - time.monotonic())
        acquired = self._lock.acquire(timeout=rem)
        if acquired:
            try:
                with self._fence_lock:
                    self.closed = True
                    # Move all active workers into draining; remove ONLY after confirmed stopped (P1-A02).
                    for cid, worker in list(self.workers.items()):
                        self.draining[cid] = worker
                    self.workers.clear()
                    self.sources.clear()
                    workers = list(self.draining.items())
                self._publish()
            finally:
                self._lock.release()
        else:
            ok = False
            log.warning("supervisor: config lock busy at shutdown (deadline exceeded); fencing snapshot")
            with self._fence_lock:
                workers = list(self.workers.items()) + list(self.draining.items())
        for cid, worker in workers:
            self._fence_worker(cid, worker)
        if not workers:
            return ok
        # 2) Unregister and stop ALL workers (even a single one) in parallel against one
        #    shared monotonic deadline so a stuck tracker/capture cannot exceed stop_grace_period.
        results = {}
        threads = []

        def _stop_one(c, w):
            cam_ok = True
            if self.scheduler is not None:
                try:
                    rem_u = max(0.0, deadline - time.monotonic())
                    cam_ok &= (self.scheduler.unregister(c, timeout=rem_u) is not False)
                except Exception:
                    log.exception("camera %s: unregistering from scheduler failed", c)
                    cam_ok = False
            try:
                rem_w = max(0.0, deadline - time.monotonic())
                cam_ok &= (w.stop(timeout=rem_w) is not False)
            except Exception:
                log.exception("camera %s: stopping the worker failed", c)
                cam_ok = False
            results[c] = cam_ok
            if cam_ok:
                with self._fence_lock:
                    if self.draining.get(c) is w:
                        del self.draining[c]

        for cid, worker in workers:
            t = threading.Thread(target=_stop_one, args=(cid, worker), name=f"stop-cam-{cid}", daemon=True)
            t.start()
            threads.append((cid, t))
        for cid, t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                ok = False
            else:
                ok &= bool(results.get(cid, False))
        return ok
