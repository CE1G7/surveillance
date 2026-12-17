"""Reconciles running camera workers with the applied edge configuration."""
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
        self.factory = factory
        self.heartbeat = heartbeat
        self.override = override
        self.serve_fixed = serve_fixed
        self.scheduler = scheduler
        self.stop_timeout = stop_timeout
        self.apply_timeout = apply_timeout
        self.workers: dict = {}
        self.sources: dict = {}
        self.drone_id: int | None = None
        self.problems: list[str] = []
        self.applied_version: int | None = None
        self.closed = False
        self._lock = threading.Lock()

    def desired(self, config: EdgeConfig) -> dict:
        problems, want = [], {}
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
        with self._lock:
            if self.closed:
                return True
            want = self.desired(config)
            failed = []
            for cid in list(self.workers):
                if cid not in want or want[cid] != self.sources[cid]:
                    why = "removed or disabled" if cid not in want else "source changed"
                    self._stop_worker(cid, why)
            for cid, source in want.items():
                try:
                    runtime = runtime_for(config, cid)
                    worker = self.workers.get(cid)
                    if worker is not None:
                        if worker.apply_config(runtime, wait=self.apply_timeout) is False:
                            raise RuntimeError(f"v{config.version} not applied")
                        continue
                    worker = self.factory(runtime, source)
                except Exception:
                    log.exception("camera %s: worker create/reconfigure failed", cid)
                    failed.append(cid)
                    continue
                if worker is None:
                    self.problems.append(f"camera {cid} not served")
                    continue
                try:
                    worker.start()
                except Exception:
                    log.exception("camera %s: worker start failed", cid)
                    failed.append(cid)
                    try:
                        worker.stop(timeout=self.stop_timeout)
                    except Exception:
                        pass
                    continue
                self.workers[cid], self.sources[cid] = worker, source
                if self.scheduler is not None:
                    self.scheduler.register(worker)
                log.info("camera %s: worker started (%s, v%s)", cid, source[0], config.version)
            self._publish()
            if failed:
                log.error("configuration v%s not fully applied: cameras %s failed", config.version, failed)
                return False
            self.applied_version = config.version
            return True

    def _stop_worker(self, cid: int, why: str, timeout: float | None = None) -> bool:
        worker = self.workers.pop(cid, None)
        self.sources.pop(cid, None)
        if worker is None:
            return True
        log.info("camera %s: stopping worker (%s)", cid, why)
        ok = True
        if self.scheduler is not None:
            try:
                ok &= self.scheduler.unregister(cid, timeout=self.stop_timeout if timeout is None else timeout) is not False
            except Exception:
                ok = False
        try:
            ok &= worker.stop(timeout=self.stop_timeout if timeout is None else timeout) is not False
        except Exception:
            log.exception("camera %s: stopping worker failed", cid)
            ok = False
        return ok

    def _publish(self) -> None:
        if self.heartbeat is not None:
            self.heartbeat.cameras = {cid: w.framebuffer for cid, w in self.workers.items()}
            self.heartbeat.workers = dict(self.workers)

    def stop_all(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            self.closed = True
            items = list(self.workers.items())
            self.workers.clear()
            self.sources.clear()
            self._publish()
        if not items:
            return True
        results: dict[int, bool] = {}

        def _stop_one(cid, w):
            ok = True
            if self.scheduler is not None:
                try:
                    ok &= self.scheduler.unregister(cid, timeout=max(0.0, deadline - time.monotonic())) is not False
                except Exception:
                    ok = False
            try:
                ok &= w.stop(timeout=max(0.0, deadline - time.monotonic())) is not False
            except Exception:
                ok = False
            results[cid] = ok

        threads = [threading.Thread(target=_stop_one, args=(cid, w), name=f"stop-cam-{cid}", daemon=True)
                   for cid, w in items]
        for t in threads:
            t.start()
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        return all(not t.is_alive() for t in threads) and all(results.values())
