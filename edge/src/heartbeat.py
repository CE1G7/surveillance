"""Heartbeat and conditional configuration sync with the edge API."""
import logging
import threading
import time
from collections import Counter

from config import ConfigError, ConfigStore, EdgeConfig, parse_config
from eventemitter import EdgeApi

log = logging.getLogger(__name__)
STREAMING_WITHIN_S, RETRY_SECONDS = 5, 5.0


class Heartbeat:
    def __init__(self, api: EdgeApi, cameras: dict, interval_s: float = 30, *, store: ConfigStore | None = None,
                 monotonic=time.monotonic, retry_s: float = RETRY_SECONDS):
        self.api, self.cameras, self.workers = api, cameras, {}
        self.interval_s, self.retry_s = float(interval_s), min(float(retry_s), float(interval_s))
        self.store, self.monotonic, self.started = store, monotonic, monotonic()
        self.latest_config_version = self.config = self._thread = None
        self.listeners, self.stats = [], Counter()
        self._lock, self._stop = threading.RLock(), threading.Event()

    @property
    def applied_config_version(self) -> int | None:
        return None if self.config is None else self.config.version

    config_version = applied_config_version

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
            self._stop.wait(self.retry_s if self.config is None else self.interval_s)

    def camera_status(self) -> list[dict]:
        now, workers = self.monotonic(), dict(self.workers)
        out = []
        for cid, fb in dict(self.cameras).items():
            last, w = getattr(fb, "last_frame_at", None), workers.get(cid)
            fresh = last is not None and (now - last) < STREAMING_WITHIN_S
            cap = getattr(w, "capture", None)
            live = True if cap is None or not hasattr(cap, "streaming") else bool(cap.streaming)
            out.append({"camera_id": cid, "streaming": bool(fresh and getattr(w, "healthy", True) and live)})
        return out

    def beat(self) -> None:
        reply = self.api.heartbeat(self.applied_config_version, self.uptime_seconds(), self.camera_status())
        self.stats["beats"] += 1
        latest = reply.get("latest_config_version")
        if isinstance(latest, int) and not isinstance(latest, bool):
            self.latest_config_version = latest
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
                if (raw := self.api.get_config(None)) is None:
                    raise ConfigError("304 Not Modified without a valid local configuration")
            try:
                config = parse_config(raw)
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
        if self.store is None or (config := self.store.load()) is None:
            return False
        with self._lock:
            if self.config is not None and self.config.version >= config.version:
                return False
            log.info("configuration v%s loaded from %s (offline start)", config.version, self.store.path)
            return self._apply(config)

    def _apply(self, config: EdgeConfig) -> bool:
        ok = True
        for listener in list(self.listeners):
            try:
                ok &= listener(config) is not False
            except Exception:
                ok = False
                log.exception("applying configuration v%s failed", config.version)
        if not ok:
            self.stats["apply_failures"] += 1
            return False
        self.config = config
        self.stats["applied"] += 1
        log.info("configuration v%s applied (%d cameras)", config.version, len(config.cameras))
        return True
