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
                 monotonic=time.monotonic, retry_s: float = DEGRADED_RETRY_S):
        self.api = api
        self.cameras = cameras           # camera_id -> framebuffer; replaced as a whole, never mutated
        self.interval_s = float(interval_s)
        self.retry_s = min(float(retry_s), self.interval_s)
        self.store = store
        self.monotonic = monotonic
        self.started = monotonic()
        self.latest_config_version = None   # announced by the API
        self.config: EdgeConfig | None = None
        self.listeners = []              # called with each newly applied EdgeConfig
        self.stats = dict(beats=0, beat_failures=0, fetches=0, not_modified=0, fetch_failures=0,
                          invalid=0, applied=0)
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
        return self.config is None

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
            self._stop.wait(self.retry_s if self.config is None else self.interval_s)

    # --- protocol -------------------------------------------------------------------

    def beat(self):
        now = self.monotonic()
        cameras = [{"camera_id": cid, "streaming": fb.last_frame_at is not None
                    and now - fb.last_frame_at < STREAMING_WITHIN_S}
                   for cid, fb in self.cameras.items()]
        reply = self.api.heartbeat(self.applied_config_version, self.uptime_seconds(), cameras)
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
            self._apply(config)
            return True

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
            return True

    def _persist(self, config):
        if self.store is None:
            return
        try:
            self.store.save(config)
        except OSError as e:
            log.error("could not store configuration v%s: %s", config.version, e)

    def _apply(self, config: EdgeConfig):
        self.config = config
        self.stats["applied"] += 1
        log.info("configuration v%s applied (%d cameras)", config.version, len(config.cameras))
        for listener in list(self.listeners):
            try:
                listener(config)
            except Exception:
                log.exception("applying configuration v%s failed", config.version)
