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
        self.sources = {}   # camera id -> source spec it was started with
        self.drone_id = None
        self.problems = []  # why something is not served (degraded state)
        self.applied_version = None
        self.closed = False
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
            if self.closed:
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
                try:
                    worker.start()
                except Exception:
                    log.exception("camera %s: worker could not be started", cid)
                    failed.append(cid)
                    self.problems.append(f"camera {cid} failed to start")
                    try:
                        worker.stop(timeout=self.stop_timeout)
                    except Exception:
                        log.exception("camera %s: stopping the failed worker failed", cid)
                    continue
                self.workers[cid], self.sources[cid] = worker, source
                if self.scheduler is not None:
                    self.scheduler.register(worker)
                log.info("camera %s: worker started (%s, configuration v%s)", cid, source[0], config.version)
            self._publish()
            if failed:
                log.error("configuration v%s not fully applied: cameras %s failed", config.version, failed)
                return False
            self.applied_version = config.version
            return True

    def _stop(self, cid, why):
        worker = self.workers.pop(cid)
        self.sources.pop(cid, None)
        if self.scheduler is not None:
            try:
                self.scheduler.unregister(cid, timeout=self.stop_timeout)
            except Exception:
                log.exception("camera %s: unregistering from scheduler failed", cid)
        log.info("camera %s: stopping worker (%s)", cid, why)
        self.draining[cid] = worker
        self._drain(cid)

    def _drain(self, cid) -> bool:
        """Stop a fenced worker. True once it is really stopped; otherwise it stays
        in ``draining`` and the application is not confirmed."""
        worker = self.draining[cid]
        try:
            stopped = worker.stop(timeout=self.stop_timeout) is not False
        except Exception:
            log.exception("camera %s: stopping the worker failed", cid)
            stopped = False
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
        with self._lock:
            self.closed = True
            workers = list(self.workers.items()) + list(self.draining.items())
            self.workers.clear()
            self.sources.clear()
            self.draining.clear()
            self._publish()
        # 1) Fence every worker synchronously so zero new alerts can confirm.
        for cid, worker in workers:
            fence = getattr(worker, "fence", None)
            if fence is not None:
                try:
                    fence()
                except Exception:
                    log.exception("camera %s: fencing worker failed", cid)
        ok = True
        if self.scheduler is not None:
            for cid, _ in workers:
                try:
                    rem = max(0.05, min(0.5, deadline - time.monotonic()))
                    ok &= bool(self.scheduler.unregister(cid, timeout=rem))
                except Exception:
                    log.exception("camera %s: unregistering from scheduler failed", cid)
                    ok = False
        if not workers:
            return ok
        # 2) Stop all workers in parallel against one shared deadline (P2-04).
        if len(workers) == 1:
            cid, worker = workers[0]
            try:
                ok &= bool(worker.stop(timeout=max(0.0, deadline - time.monotonic())))
            except Exception:
                log.exception("camera %s: stopping the worker failed", cid)
                ok = False
            return ok
        results = {}
        threads = []

        def _stop_one(c, w):
            try:
                results[c] = bool(w.stop(timeout=max(0.0, deadline - time.monotonic())))
            except Exception:
                log.exception("camera %s: stopping the worker failed", c)
                results[c] = False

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
