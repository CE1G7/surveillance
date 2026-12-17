"""Heartbeat and conditional configuration sync with the edge API."""
import logging
import threading
import time

from config import ConfigError, ConfigStore, EdgeConfig, parse_config
from eventemitter import EdgeApi

log = logging.getLogger(__name__)

STREAMING_WITHIN_S = 5
DEGRADED_RETRY_S = 5.0


class Heartbeat:
    def __init__(self, api: EdgeApi, cameras: dict, interval_s: float = 30, *, store: ConfigStore | None = None,
                 scheduler=None, monotonic=time.monotonic, retry_s: float = DEGRADED_RETRY_S):
        self.api, self.cameras, self.workers, self.scheduler = api, cameras, {}, scheduler
        self.interval_s = float(interval_s)
        self.retry_s = min(float(retry_s), self.interval_s)
        self.store, self.monotonic, self.started = store, monotonic, monotonic()
        self.latest_config_version: int | None = None
        self.config: EdgeConfig | None = None
        self.pending_config: EdgeConfig | None = None
        self.listeners: list = []
        self.stats = dict(beats=0, beat_failures=0, fetches=0, not_modified=0, fetch_failures=0,
                          invalid=0, applied=0, apply_failures=0)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def applied_config_version(self) -> int | None:
        return None if self.config is None else self.config.version

    @property
    def config_version(self) -> int | None:
        return self.applied_config_version

    @property
    def degraded(self) -> bool:
        sched_bad = bool(self.scheduler is not None and getattr(self.scheduler, "degraded", False))
        return self.config is None or self.pending_config is not None or bool(self.unhealthy_cameras()) or sched_bad

    def unhealthy_cameras(self) -> list[int]:
        bad = [
            cid for cid, w in dict(self.workers).items()
            if not getattr(w, "healthy", True) or (self.scheduler is not None and not self.scheduler.camera_healthy(cid))
        ]
        return sorted(bad)

    def uptime_seconds(self) -> int:
        return max(0, int(self.monotonic() - self.started))

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = None) -> bool:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.beat()
            except Exception as e:
                self.stats["beat_failures"] += 1
                log.warning("heartbeat failed: %s", e)
                if self.config is None:
                    self._try_refresh()
            retry = self.config is None or self.pending_config is not None
            self._stop.wait(self.retry_s if retry else self.interval_s)

    def camera_status(self) -> list[dict]:
        now = self.monotonic()
        workers, sched = dict(self.workers), self.scheduler
        out = []
        for cid, fb in dict(self.cameras).items():
            last = getattr(fb, "last_frame_at", None)
            fresh = last is not None and (now - last) < STREAMING_WITHIN_S
            w = workers.get(cid)
            healthy = getattr(w, "healthy", True) and (True if sched is None else sched.camera_healthy(cid))
            cap = getattr(w, "capture", None) or getattr(w, "rtmp_server", None)
            live = True if cap is None or not hasattr(cap, "streaming") else bool(cap.streaming)
            out.append({"camera_id": cid, "streaming": bool(fresh and healthy and live)})
        return out

    def health_details(self) -> dict:
        sched = self.scheduler
        sm = sched.metrics() if sched is not None and hasattr(sched, "metrics") else {}
        cam_map, workers = sm.get("cameras", {}), dict(self.workers)
        cameras = {}
        for row in self.camera_status():
            cid = row["camera_id"]
            cm, w = cam_map.get(cid, {}), workers.get(cid)
            fps = cm["achieved_fps"] if "achieved_fps" in cm else round(getattr(w, "analysed_fps", 0.0), 2)
            cameras[str(cid)] = {
                "streaming": row["streaming"],
                "healthy": bool(getattr(w, "healthy", True)) and (True if sched is None else sched.camera_healthy(cid)),
                "degraded": bool(cm.get("degraded", False)),
                "analysed_fps": fps,
                "target_fps": cm.get("target_fps"),
            }
        consumer_ok = True if sched is None else bool(getattr(sched, "consumer_healthy", True))
        return {
            "healthy": bool(consumer_ok and not self.unhealthy_cameras()),
            "degraded": self.degraded,
            "overloaded": bool(sm.get("overloaded", False)),
            "consumer_healthy": consumer_ok,
            "consecutive_gpu_errors": sm.get("consecutive_gpu_errors", 0),
            "last_success_at": sm.get("last_success_at"),
            "cameras": cameras,
        }

    def beat(self) -> None:
        if self.pending_config is not None:
            self.retry_apply()
        reply = self.api.heartbeat(self.applied_config_version, self.uptime_seconds(), self.camera_status())
        self.stats["beats"] += 1
        latest = reply.get("latest_config_version")
        if isinstance(latest, int) and not isinstance(latest, bool):
            self.latest_config_version = latest
        if self.pending_config is not None and latest == self.pending_config.version:
            return
        if self.config is None or reply.get("config_changed") or latest != self.applied_config_version:
            self._try_refresh()

    def _try_refresh(self) -> bool:
        try:
            return self.refresh()
        except Exception as e:
            self.stats["fetch_failures"] += 1
            log.warning("configuration download failed, keeping v%s: %s", self.applied_config_version, e)
            return False

    def refresh(self) -> bool:
        with self._lock:
            current = self.config
            self.stats["fetches"] += 1
            raw = self.api.get_config(None if current is None else current.version)
            if raw is None:
                if current is not None:
                    self.stats["not_modified"] += 1
                    return False
                raw = self.api.get_config(None)
                if raw is None:
                    raise ConfigError("304 Not Modified without a valid local configuration")
            try:
                config = parse_config(raw, previous=current)
            except ConfigError as e:
                self.stats["invalid"] += 1
                log.error("configuration rejected, keeping v%s: %s", self.applied_config_version, e)
                return False
            if current is not None and config.version < current.version:
                return False
            if self.store is not None:
                try:
                    self.store.save(config)
                except OSError as e:
                    log.error("could not store configuration v%s: %s", config.version, e)
            return self._apply(config)

    def load_offline(self) -> bool:
        if self.store is None:
            return False
        config = self.store.load()
        if config is None:
            return False
        with self._lock:
            if self.config is not None and self.config.version >= config.version:
                return False
            log.info("configuration v%s loaded from %s (offline start)", config.version, self.store.path)
            self._apply(config)
            return True

    def retry_apply(self) -> bool:
        with self._lock:
            cfg = self.pending_config
            if cfg is None or (self.config is not None and cfg.version < self.config.version):
                self.pending_config = None
                return True
            return self._apply(cfg)

    def _apply(self, config: EdgeConfig) -> bool:
        ok = True
        for listener in list(self.listeners):
            try:
                if listener(config) is False:
                    ok = False
            except Exception:
                ok = False
                log.exception("applying configuration v%s failed", config.version)
        if not ok:
            self.pending_config = config
            self.stats["apply_failures"] += 1
            return False
        self.config, self.pending_config = config, None
        self.stats["applied"] += 1
        log.info("configuration v%s applied (%d cameras)", config.version, len(config.cameras))
        return True
