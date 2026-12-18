"""Reconciles running camera workers with the applied edge configuration."""
import logging
import threading
import time

from config import ConfigError, EdgeConfig, select_drone
from worker import runtime_for

log = logging.getLogger(__name__)
DRONE_STREAM, RTSP = "drone-stream", "rtsp"


class CameraSupervisor:
    def __init__(self, factory, heartbeat=None, *, override: int | None = None,
                 serve_fixed: bool = False, stop_timeout: float = 2.0):
        self.factory, self.heartbeat = factory, heartbeat
        self.override, self.serve_fixed, self.stop_timeout = override, serve_fixed, stop_timeout
        self.workers, self.sources, self.drone_id, self.applied_version = {}, {}, None, None
        self.closed, self._lock = False, threading.Lock()

    def desired(self, config: EdgeConfig) -> dict:
        want = {}
        try:
            self.drone_id = select_drone(config, self.override)
        except ConfigError as e:
            self.drone_id = None
            log.error("drone stream not attributed: %s", e)
        if self.drone_id is not None:
            want[self.drone_id] = (DRONE_STREAM, config.camera(self.drone_id).kind)
        for cam in config.cameras.values():
            if cam.kind == "fixed" and cam.enabled and cam.id not in want:
                if self.serve_fixed:
                    want[cam.id] = (RTSP, cam.kind, cam.rtsp_url)
                else:
                    log.warning("fixed camera %s not served (RTSP ingestion disabled)", cam.id)
        return want

    def apply(self, config: EdgeConfig) -> bool:
        with self._lock:
            if self.closed:
                return True
            want, failed = self.desired(config), []
            for cid in list(self.workers):
                if cid not in want or want[cid] != self.sources[cid]:
                    self._stop_worker(cid, "removed or disabled" if cid not in want else "source changed")
            for cid, source in want.items():
                worker = None
                try:
                    runtime = runtime_for(config, cid)
                    if cid in self.workers:
                        if self.workers[cid].apply_config(runtime) is False:
                            raise RuntimeError(f"v{config.version} not applied")
                        continue
                    if (worker := self.factory(runtime, source)) is None:
                        continue
                    worker.start()
                    self.workers[cid], self.sources[cid] = worker, source
                    log.info("camera %s: worker started (%s, v%s)", cid, source[0], config.version)
                except Exception:
                    log.exception("camera %s: worker apply/start failed", cid)
                    failed.append(cid)
                    if worker is not None and cid not in self.workers:
                        try:
                            worker.stop(timeout=self.stop_timeout)
                        except Exception:
                            pass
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
        try:
            return worker.stop(timeout=self.stop_timeout if timeout is None else timeout) is not False
        except Exception:
            log.exception("camera %s: stopping worker failed", cid)
            return False

    def _publish(self) -> None:
        if self.heartbeat is not None:
            self.heartbeat.cameras = {cid: w.framebuffer for cid, w in self.workers.items()}
            self.heartbeat.workers = dict(self.workers)

    def stop_all(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            self.closed, items = True, list(self.workers.items())
            self.workers.clear()
            self.sources.clear()
            self._publish()
        if not items:
            return True
        results: dict[int, bool] = {}

        def _stop_one(cid, w):
            try:
                results[cid] = w.stop(timeout=max(0.0, deadline - time.monotonic())) is not False
            except Exception:
                results[cid] = False

        threads = [threading.Thread(target=_stop_one, args=(cid, w), name=f"stop-cam-{cid}", daemon=True)
                   for cid, w in items]
        for t in threads:
            t.start()
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        return all(not t.is_alive() for t in threads) and all(results.values())
