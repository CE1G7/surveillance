"""Reconciles the running camera workers with each applied configuration.

* The drone stream is filed under :func:`config.select_drone` (``CAMERA_ID``
  override or the only enabled drone). No drone, an ambiguous choice or an unusable
  override means *no* drone worker: frames are never attributed to a guessed id.
* A new camera starts a worker; a removed or disabled one is stopped, which seals
  its confirmed episodes without promoting candidates and leaves every alert and
  clip already persisted in the event buffer untouched.
* A different source (kind or URL) restarts the worker: new capture, new tracker,
  no hit of the old source carried over. Zones and detection parameters are
  handed to the running worker, which swaps them in between frames.
* The heartbeat's camera map is replaced as a whole after every reconciliation.
* :meth:`CameraSupervisor.apply` returns ``False`` when a required worker could not
  be created, started or reconfigured: the heartbeat then keeps reporting the
  previous applied version and retries. A source this build cannot serve (the
  factory returns None) is a reported problem, not a failure to retry.
"""
import logging
import threading

from config import ConfigError, EdgeConfig, select_drone
from worker import runtime_for

log = logging.getLogger(__name__)

DRONE_STREAM = "drone-stream"
RTSP = "rtsp"


class CameraSupervisor:
    def __init__(self, factory, heartbeat=None, *, override: int | None = None, serve_fixed: bool = False,
                 stop_timeout: float = 2.0):
        """``factory(runtime, source)`` returns an unstarted worker, or None when the
        source cannot be served by this edge."""
        self.factory = factory
        self.heartbeat = heartbeat
        self.override = override
        self.serve_fixed = serve_fixed
        self.stop_timeout = stop_timeout
        self.workers = {}   # camera id -> worker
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
            for cid in list(self.workers):
                if cid not in want or want[cid] != self.sources[cid]:
                    why = "removed or disabled" if cid not in want else "source changed"
                    self._stop(cid, why)
            for cid, source in want.items():
                try:
                    runtime = runtime_for(config, cid)
                    worker = self.workers.get(cid)
                    if worker is not None:
                        worker.apply_config(runtime)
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
        log.info("camera %s: worker stopped (%s)", cid, why)
        try:
            worker.stop(timeout=self.stop_timeout)
        except Exception:
            log.exception("camera %s: stopping the worker failed", cid)

    def _publish(self):
        if self.heartbeat is not None:
            self.heartbeat.cameras = {cid: w.framebuffer for cid, w in self.workers.items()}
            self.heartbeat.workers = dict(self.workers)

    def stop_all(self, timeout: float) -> bool:
        with self._lock:
            self.closed = True
            workers = list(self.workers.items())
            self.workers.clear()
            self.sources.clear()
            self._publish()
        ok = True
        share = timeout / max(1, len(workers))
        for cid, worker in workers:
            try:
                ok &= bool(worker.stop(timeout=share))
            except Exception:
                log.exception("camera %s: stopping the worker failed", cid)
                ok = False
        return ok
