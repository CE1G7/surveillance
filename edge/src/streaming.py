"""Per-camera RTMP/RTSP capture with isolated options, timeouts and reconnection (3B).

* Each camera opens its own PyAV/FFmpeg container with per-instance options:
  ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` is never set globally, so standalone RTMP
  listening (``EDGE_RTMP_LISTEN=1``) cannot leak ``listen=1`` onto RTSP fixed
  cameras, and two listeners can never bind the same port.
* RTSP uses TCP transport by default (``RTSP_TRANSPORT=tcp``) with explicit open
  and read timeouts. Server reachability (TCP connect) is distinguished from
  stream availability (e.g. MediaMTX running while no drone publishes yet).
* On disconnect, stall or read error, capture releases the source, bumps the
  ``FrameBuffer`` stream epoch (sealing open windows and invalidating in-flight
  results of the old connection), reports ``streaming=False`` immediately, and
  reconnects with bounded exponential backoff plus jitter.
* ``streaming`` returns to ``True`` only after a fresh frame is decoded. Capture
  FPS is tracked separately from analysed FPS.
"""
import logging
import os
import random
import socket
import threading
import time
from collections import deque
from urllib.parse import urlparse

import av

from framebuffer import FrameBuffer

log = logging.getLogger(__name__)

RTSP_TRANSPORT = os.environ.get("RTSP_TRANSPORT", "tcp").strip().lower() or "tcp"
STREAM_OPEN_TIMEOUT_S = float(os.environ.get("EDGE_STREAM_OPEN_TIMEOUT_S", "3.0"))
STREAM_READ_TIMEOUT_S = float(os.environ.get("EDGE_STREAM_READ_TIMEOUT_S", "3.0"))
STREAM_STALE_S = float(os.environ.get("EDGE_STREAM_STALE_S", "5.0"))
RECONNECT_INITIAL_S = float(os.environ.get("EDGE_RECONNECT_INITIAL_S", "0.5"))
RECONNECT_MAX_S = float(os.environ.get("EDGE_RECONNECT_MAX_S", "15.0"))
RECONNECT_JITTER = float(os.environ.get("EDGE_RECONNECT_JITTER", "0.25"))

_LISTEN_LOCK = threading.Lock()
_LISTEN_ENDPOINTS: set[tuple[str, int]] = set()


class ListenConflictError(RuntimeError):
    """Two standalone RTMP listeners tried to bind the same host:port."""


def _endpoint_key(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    host = (parsed.hostname or "0.0.0.0").lower()
    default_port = 1935 if parsed.scheme.lower() in ("rtmp", "rtmps") else 8554
    return host, int(parsed.port or default_port)


def probe_server(url: str, timeout_s: float = 2.0) -> tuple[bool, str | None]:
    """Check TCP reachability of the media server separately from stream publication."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("rtsp", "rtsps", "rtmp", "rtmps"):
        return True, None
    host = parsed.hostname
    if not host:
        return False, "invalid_url"
    port = parsed.port or (8554 if scheme.startswith("rtsp") else 1935)
    try:
        with socket.create_connection((host, port), timeout=max(0.1, float(timeout_s))):
            return True, None
    except socket.gaierror as e:
        return False, f"dns_error: {e}"
    except TimeoutError:
        return False, "server_timeout"
    except OSError as e:
        return False, f"server_unreachable: {e.strerror or e}"


def build_ffmpeg_options(url: str, *, transport: str = RTSP_TRANSPORT, listen: bool = False,
                         read_timeout_s: float = STREAM_READ_TIMEOUT_S) -> dict[str, str]:
    """Per-instance FFmpeg demuxer options (never mutates process environment)."""
    scheme = (urlparse(url).scheme or "").lower()
    timeout_us = str(max(100_000, int(float(read_timeout_s) * 1_000_000)))
    opts: dict[str, str] = {
        "fflags": "nobuffer",
        "flags": "low_delay",
        "max_delay": "500000",
    }
    if scheme in ("rtsp", "rtsps"):
        if listen:
            raise ValueError("listen=True is only valid for standalone rtmp:// URLs, not RTSP")
        if transport in ("tcp", "udp", "http", "udp_multicast"):
            opts["rtsp_transport"] = transport
        opts["stimeout"] = timeout_us
    elif scheme in ("rtmp", "rtmps"):
        if listen:
            opts["listen"] = "1"
        opts["rw_timeout"] = timeout_us
    return opts


def _classify_open_error(exc: Exception, server_ok: bool) -> str:
    msg = str(exc).lower()
    if not server_ok:
        return "server_unreachable"
    if any(tok in msg for tok in ("404", "not found", "stream not found", "no such stream", "end of file", "eof")):
        return "stream_not_published"
    if "401" in msg or "403" in msg or "unauthorized" in msg:
        return "auth_failed"
    if "timed out" in msg or "timeout" in msg:
        return "open_timeout"
    return f"open_error: {type(exc).__name__}"


class _PyAVStreamSource:
    """Iterable frame reader around a PyAV container with explicit open/read timeouts."""

    def __init__(self, url: str, options: dict[str, str], timeout: tuple[float, float]):
        self._container = av.open(url, mode="r", options=options, timeout=timeout)
        if not self._container.streams.video:
            self.close()
            raise RuntimeError("stream has no video track")
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        rate = self._stream.average_rate or self._stream.guessed_rate
        self.fps = float(rate) if rate and float(rate) > 0 else None
        self._tb = self._stream.time_base
        self._iter = self._container.decode(video=0)

    def read(self):
        """Return ``(bgr_ndarray, pts_seconds_or_None)`` or ``None`` on EOF."""
        try:
            frame = next(self._iter)
        except StopIteration:
            return None
        pts = float(frame.pts * self._tb) if frame.pts is not None and self._tb else None
        return frame.to_ndarray(format="bgr24"), pts

    def close(self):
        c, self._container = self._container, None
        if c is not None:
            try:
                c.close()
            except Exception:
                pass


def open_pyav_source(url: str, options: dict[str, str], timeout: tuple[float, float]):
    return _PyAVStreamSource(url, options, timeout)


class StreamCapture:
    """Independent capture loop for one camera (RTSP client or isolated RTMP listener)."""

    def __init__(
        self,
        framebuffer: FrameBuffer,
        url: str,
        *,
        camera_id: int | None = None,
        transport: str = RTSP_TRANSPORT,
        listen: bool = False,
        open_timeout_s: float = STREAM_OPEN_TIMEOUT_S,
        read_timeout_s: float = STREAM_READ_TIMEOUT_S,
        stale_timeout_s: float = STREAM_STALE_S,
        backoff_initial_s: float = RECONNECT_INITIAL_S,
        backoff_max_s: float = RECONNECT_MAX_S,
        jitter: float = RECONNECT_JITTER,
        on_disconnect=None,
        opener=None,
        server_probe=None,
        monotonic=time.monotonic,
        rng=None,
    ):
        self.framebuffer = framebuffer
        self.url = str(url)
        self.camera_id = framebuffer.camera_id if camera_id is None else camera_id
        self.transport = str(transport)
        self.listen = bool(listen)
        self.open_timeout_s = max(0.1, float(open_timeout_s))
        self.read_timeout_s = max(0.1, float(read_timeout_s))
        self.stale_timeout_s = max(0.2, float(stale_timeout_s))
        self.backoff_initial_s = max(0.01, float(backoff_initial_s))
        self.backoff_max_s = max(self.backoff_initial_s, float(backoff_max_s))
        self.jitter = max(0.0, min(0.9, float(jitter)))
        self.on_disconnect = on_disconnect
        self._opener = opener or open_pyav_source
        self._probe = server_probe if server_probe is not None else (
            None if (opener is not None or self.listen) else probe_server
        )
        self.monotonic = monotonic
        self._rng = rng or random.Random()
        self.options = build_ffmpeg_options(
            self.url, transport=self.transport, listen=self.listen, read_timeout_s=self.read_timeout_s
        )
        self.fps = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._active_source = None
        self._listen_key = None
        self._state = "idle"
        self._connected = False
        self._last_frame_mono = None
        self._frame_times = deque(maxlen=60)
        self.server_reachable = None
        self.last_error = None
        self.stats = dict(
            attempts=0,
            connections=0,
            reconnects=0,
            disconnects=0,
            frames=0,
            server_unreachable=0,
            stream_not_published=0,
            read_errors=0,
        )
        self.thread = threading.Thread(
            target=self.run, name=f"capture-{self.camera_id}", daemon=True
        )

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def streaming(self) -> bool:
        """True only while connected AND a fresh frame arrived within ``stale_timeout_s``."""
        if self._stop.is_set():
            return False
        with self._lock:
            if not self._connected or self._last_frame_mono is None:
                return False
            return (self.monotonic() - self._last_frame_mono) < self.stale_timeout_s

    @property
    def capture_fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            if span <= 0:
                return 0.0
            if (self.monotonic() - self._frame_times[-1]) > self.stale_timeout_s:
                return 0.0
            return (len(self._frame_times) - 1) / span

    def _acquire_listen_slot(self):
        if not self.listen:
            return
        key = _endpoint_key(self.url)
        with _LISTEN_LOCK:
            if key in _LISTEN_ENDPOINTS:
                raise ListenConflictError(f"RTMP listener already active on {key[0]}:{key[1]}")
            _LISTEN_ENDPOINTS.add(key)
            self._listen_key = key

    def _release_listen_slot(self):
        key = self._listen_key
        if key is None:
            return
        with _LISTEN_LOCK:
            _LISTEN_ENDPOINTS.discard(key)
        self._listen_key = None

    def start(self):
        self._acquire_listen_slot()
        self._stop.clear()
        try:
            self.thread.start()
        except BaseException:
            self._release_listen_slot()
            raise

    def stop(self, timeout: float | None = 5.0) -> bool:
        self._stop.set()
        with self._lock:
            src = self._active_source
            self._connected = False
            self._state = "stopping"
        # Never call av.Container.close() from another thread while run() decodes;
        # only invoke an explicit thread-safe interrupt() hook if the source offers one.
        interrupt = getattr(src, "interrupt", None)
        if interrupt is not None:
            try:
                interrupt()
            except Exception:
                pass
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout)
        alive = self.thread.is_alive()
        if not alive:
            self._release_listen_slot()
            with self._lock:
                self._state = "stopped"
        return not alive

    def _next_backoff(self, failures: int) -> float:
        base = min(self.backoff_max_s, self.backoff_initial_s * (2 ** min(max(0, failures - 1), 16)))
        if self.jitter <= 0:
            return base
        factor = 1.0 + self._rng.uniform(-self.jitter, self.jitter)
        return max(0.01, base * factor)

    def _mark_disconnected(self, reason: str, had_frame: bool):
        with self._lock:
            was_connected = self._connected
            self._connected = False
            self._state = "reconnecting" if not self._stop.is_set() else "stopped"
            self.last_error = reason
            self._frame_times.clear()
            if was_connected or had_frame:
                self.stats["disconnects"] += 1
        if was_connected or had_frame:
            self.framebuffer.new_epoch()
            if self.on_disconnect is not None:
                try:
                    self.on_disconnect(reason)
                except Exception:
                    log.exception("camera %s: on_disconnect callback failed", self.camera_id)

    def run(self):
        failures = 0
        try:
            while not self._stop.is_set():
                with self._lock:
                    self._state = "connecting"
                    self.stats["attempts"] += 1
                if self._probe is not None:
                    server_ok, probe_err = self._probe(self.url, min(2.0, self.open_timeout_s))
                    self.server_reachable = server_ok
                    if not server_ok:
                        failures += 1
                        with self._lock:
                            self.stats["server_unreachable"] += 1
                            self.last_error = probe_err or "server_unreachable"
                            self._state = "reconnecting"
                        delay = self._next_backoff(failures)
                        log.warning("camera %s: media server unreachable (%s), retry in %.2fs",
                                    self.camera_id, self.last_error, delay)
                        self._stop.wait(delay)
                        continue
                else:
                    server_ok = True
                    self.server_reachable = True

                source = None
                had_frame = False
                disconnect_reason = "eof"
                try:
                    source = self._opener(self.url, dict(self.options), (self.open_timeout_s, self.read_timeout_s))
                    with self._lock:
                        self._active_source = source
                        self.fps = getattr(source, "fps", None)
                        self.stats["connections"] += 1
                        if self.stats["connections"] > 1:
                            self.stats["reconnects"] += 1
                    # New connection starts a fresh stream epoch before publishing frames.
                    self.framebuffer.new_epoch()
                    while not self._stop.is_set():
                        item = source.read()
                        if item is None:
                            disconnect_reason = "eof"
                            break
                        frame, pts = item
                        if frame is None:
                            disconnect_reason = "empty_frame"
                            break
                        self.framebuffer.set_frame(frame, self.fps, pts=pts)
                        now = self.monotonic()
                        with self._lock:
                            was_down = not self._connected
                            self._connected = True
                            self._state = "connected"
                            self._last_frame_mono = now
                            self._frame_times.append(now)
                            self.last_error = None
                            self.stats["frames"] += 1
                        if was_down:
                            log.info("camera %s: stream active (%s)", self.camera_id, self.url)
                        had_frame = True
                        failures = 0
                except Exception as e:
                    if self._stop.is_set():
                        break
                    if not had_frame and source is None:
                        disconnect_reason = _classify_open_error(e, server_ok)
                        with self._lock:
                            if disconnect_reason == "stream_not_published":
                                self.stats["stream_not_published"] += 1
                            elif disconnect_reason == "server_unreachable":
                                self.stats["server_unreachable"] += 1
                            else:
                                self.stats["read_errors"] += 1
                    else:
                        disconnect_reason = f"read_error: {type(e).__name__}: {e}"[:200]
                        with self._lock:
                            self.stats["read_errors"] += 1
                    log.warning("camera %s: stream %s (%s)", self.camera_id, disconnect_reason, self.url)
                finally:
                    with self._lock:
                        self._active_source = None
                    if source is not None:
                        try:
                            source.close()
                        except Exception:
                            pass

                if self._stop.is_set():
                    break
                self._mark_disconnected(disconnect_reason, had_frame)
                failures += 1
                delay = self._next_backoff(failures)
                self._stop.wait(delay)
        finally:
            self._release_listen_slot()
            with self._lock:
                self._connected = False
                self._state = "stopped"

    def metrics(self) -> dict:
        with self._lock:
            return dict(
                url=self.url,
                listen=self.listen,
                transport=self.transport,
                state=self._state,
                streaming=self.streaming,
                server_reachable=self.server_reachable,
                capture_fps=round(self.capture_fps, 2),
                last_error=self.last_error,
                **self.stats,
            )


class RTMPServer(StreamCapture):
    """Backward-compatible standalone RTMP listener (isolated per-instance options)."""

    def __init__(self, framebuffer: FrameBuffer, url: str = "rtmp://0.0.0.0:1935/live/stream", **kwargs):
        kwargs.setdefault("listen", True)
        super().__init__(framebuffer, url, **kwargs)
