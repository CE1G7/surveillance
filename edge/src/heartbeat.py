"""Heartbeat and configuration sync with the API.

Two versions are kept apart: ``latest_config_version`` is what the API announces,
``applied_config_version`` what the edge really applies (None until a valid
configuration exists). The heartbeat reports the *applied* one, so the API keeps
signalling a change until the edge has downloaded, validated and applied it.

A download is conditional (``If-None-Match: "<version>"`` of the valid copy): a 304
keeps the current snapshot without reading a body. Without a valid copy the GET
is unconditional. A failed or invalid download keeps the previous configuration
and version and is retried on the next beat. Every valid configuration is stored
atomically (mode 0600) so the edge can start offline.

A configuration only becomes *applied* once every listener (the camera supervisor)
has reconciled it successfully: a listener that raises or returns ``False`` leaves
the previous applied version in place, the edge ``degraded``, and the application
is retried on every beat even if the API announces nothing new.

A camera is reported ``streaming`` only if frames arrive *and* its worker is
healthy: a worker whose inference loop died or keeps failing is not "streaming".
"""
import logging
import threading
import time

from config import ConfigError, ConfigStore, EdgeConfig, parse_config
from eventemitter import EdgeApi

log = logging.getLogger(__name__)

STREAMING_WITHIN_S = 5      # a camera is "streaming" if a frame arrived this recently
DEGRADED_RETRY_S = 5.0      # without a valid configuration, retry sooner than the beat


class Heartbeat:
    def __init__(self, api: EdgeApi, cameras: dict, interval_s: float = 30, *, store: ConfigStore | None = None,
                 scheduler=None, monotonic=time.monotonic, retry_s: float = DEGRADED_RETRY_S):
        self.api = api
        self.cameras = cameras           # camera_id -> framebuffer; replaced as a whole, never mutated
        self.workers = {}                # camera_id -> worker (``healthy``); replaced as a whole
        self.scheduler = scheduler
        self.interval_s = float(interval_s)
        self.retry_s = min(float(retry_s), self.interval_s)
        self.store = store
        self.monotonic = monotonic
        self.started = monotonic()
        self.latest_config_version = None   # announced by the API
        self.config: EdgeConfig | None = None      # the last configuration applied successfully
        self.pending_config: EdgeConfig | None = None  # validated, its application failed: retried
        self.listeners = []              # called with each new EdgeConfig; False/raise = not applied
        self.stats = dict(beats=0, beat_failures=0, fetches=0, not_modified=0, fetch_failures=0,
                          invalid=0, applied=0, apply_failures=0)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None

    # --- versions -----------------------------------------------------------------

    @property
    def applied_config_version(self) -> int | None:
        config = self.config
        return None if config is None else config.version

    @property
    def config_version(self) -> int | None:
        """The version events are stamped with when no decision carries its own."""
        return self.applied_config_version

    @property
    def degraded(self) -> bool:
        sched_degraded = bool(self.scheduler is not None and getattr(self.scheduler, "degraded", False))
        return (self.config is None or self.pending_config is not None
                or bool(self.unhealthy_cameras()) or sched_degraded)

    def unhealthy_cameras(self) -> list:
        bad = set()
        for cid, w in dict(self.workers).items():
            if not getattr(w, "healthy", True):
                bad.add(cid)
            elif self.scheduler is not None and not self.scheduler.camera_healthy(cid):
                bad.add(cid)
        return sorted(bad)

    def uptime_seconds(self) -> int:
        return max(0, int(self.monotonic() - self.started))

    # --- lifecycle ----------------------------------------------------------------

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = None) -> bool:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def _run(self):
        while not self._stop.is_set():
            try:
                self.beat()
            except Exception as e:
                self.stats["beat_failures"] += 1
                log.warning("heartbeat failed: %s", e)
                if self.config is None:
                    self._try_refresh()  # still try to get a configuration
            if self.config is None:
                log.error("no valid configuration: degraded, no alert is attributed (retry in %.0fs)",
                          self.retry_s)
            retry = self.config is None or self.pending_config is not None
            self._stop.wait(self.retry_s if retry else self.interval_s)

    # --- protocol -------------------------------------------------------------------

    def camera_status(self) -> list:
        now = self.monotonic()
        workers = dict(self.workers)
        sched = self.scheduler
        out = []
        for cid, fb in dict(self.cameras).items():
            last = getattr(fb, "last_frame_at", None)
            fresh = last is not None and now - last < STREAMING_WITHIN_S
            worker = workers.get(cid)
            healthy = getattr(worker, "healthy", True)
            if sched is not None and not sched.camera_healthy(cid):
                healthy = False
            capture = getattr(worker, "capture", None) or getattr(worker, "rtmp_server", None)
            capture_live = True if capture is None or not hasattr(capture, "streaming") else bool(capture.streaming)
            out.append({"camera_id": cid, "streaming": bool(fresh and healthy and capture_live)})
        return out

    def health_details(self) -> dict:
        """Rich local status for EDGE_HEALTH_FILE (keeps HTTP heartbeat schema clean)."""
        sched = self.scheduler
        sched_m = sched.metrics() if sched is not None and hasattr(sched, "metrics") else None
        cam_map = (sched_m or {}).get("cameras", {})
        cameras = {}
        for row in self.camera_status():
            cid = row["camera_id"]
            cm = cam_map.get(cid, {})
            worker = dict(self.workers).get(cid)
            if "achieved_fps" in cm:
                analysed_fps = cm["achieved_fps"]
            else:
                analysed_fps = round(getattr(worker, "analysed_fps", 0.0), 2)
            cameras[str(cid)] = {
                "streaming": row["streaming"],
                "healthy": bool(getattr(worker, "healthy", True)) and (
                    True if sched is None else sched.camera_healthy(cid)
                ),
                "degraded": bool(cm.get("degraded", False)),
                "analysed_fps": analysed_fps,
                "target_fps": cm.get("target_fps"),
            }
        consumer_healthy = True if sched is None else bool(getattr(sched, "consumer_healthy", True))
        return {
            "healthy": bool(consumer_healthy and not self.unhealthy_cameras()),
            "degraded": self.degraded,
            "overloaded": bool((sched_m or {}).get("overloaded", False)),
            "consumer_healthy": consumer_healthy,
            "consecutive_gpu_errors": (sched_m or {}).get("consecutive_gpu_errors", 0),
            "last_success_at": (sched_m or {}).get("last_success_at"),
            "cameras": cameras,
        }

    def beat(self):
        if self.pending_config is not None:
            self.retry_apply()  # a failed application is retried whatever the API says
        reply = self.api.heartbeat(self.applied_config_version, self.uptime_seconds(), self.camera_status())
        self.stats["beats"] += 1
        latest = reply.get("latest_config_version")
        if isinstance(latest, int) and not isinstance(latest, bool):
            self.latest_config_version = latest
        pending = self.pending_config
        if pending is not None and latest == pending.version:
            return  # already downloaded and valid: only its application is missing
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
        """Download and apply the configuration. True when a new one was applied."""
        with self._lock:
            current = self.config
            self.stats["fetches"] += 1
            raw = self.api.get_config(None if current is None else current.version)
            if raw is None:
                if current is not None:
                    self.stats["not_modified"] += 1
                    return False
                raw = self.api.get_config(None)  # a 304 without a valid copy: ask again
                if raw is None:
                    raise ConfigError("304 Not Modified without a valid local configuration")
            try:
                config = parse_config(raw, previous=current)
            except ConfigError as e:
                self.stats["invalid"] += 1
                log.error("configuration rejected, keeping v%s: %s", self.applied_config_version, e)
                return False
            if current is not None and config.version < current.version:
                log.warning("configuration v%s older than the applied v%s: ignored", config.version,
                            current.version)
                return False
            self._persist(config)
            return self._apply(config)

    def load_offline(self) -> bool:
        """Apply the stored configuration, if still valid (start without network)."""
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
            return True  # loaded; if its application failed it is retried on every beat

    def _persist(self, config):
        if self.store is None:
            return
        try:
            self.store.save(config)
        except OSError as e:
            log.error("could not store configuration v%s: %s", config.version, e)

    def retry_apply(self) -> bool:
        with self._lock:
            config = self.pending_config
            if config is None:
                return True
            if self.config is not None and config.version < self.config.version:
                self.pending_config = None
                return True
            return self._apply(config)

    def _apply(self, config: EdgeConfig) -> bool:
        """Hand ``config`` to every listener; it is *applied* (and reported) only if
        all of them succeed. Otherwise it stays pending and is retried."""
        ok = True
        for listener in list(self.listeners):
            try:
                if listener(config) is False:
                    ok = False
                    log.error("applying configuration v%s failed: %s", config.version,
                              getattr(listener, "__qualname__", listener))
            except Exception:
                ok = False
                log.exception("applying configuration v%s failed", config.version)
        if not ok:
            self.pending_config = config
            self.stats["apply_failures"] += 1
            log.error("configuration v%s not applied: still reporting v%s (degraded, retrying)",
                      config.version, self.applied_config_version)
            return False
        self.config = config
        self.pending_config = None
        self.stats["applied"] += 1
        log.info("configuration v%s applied (%d cameras)", config.version, len(config.cameras))
        return True
