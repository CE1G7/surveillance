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
import inspect
import logging
import os
import random
import re
import socket
import threading
import time
from collections import deque
from urllib.parse import urlparse, urlunparse

import av

from framebuffer import FrameBuffer

log = logging.getLogger(__name__)

RTSP_TRANSPORT = os.environ.get("RTSP_TRANSPORT", "tcp").strip().lower() or "tcp"
STREAM_OPEN_TIMEOUT_S = float(os.environ.get("EDGE_STREAM_OPEN_TIMEOUT_S", "3.0"))
STREAM_READ_TIMEOUT_S = float(os.environ.get("EDGE_STREAM_READ_TIMEOUT_S", "3.0"))
STREAM_STALE_S = float(os.environ.get("EDGE_STREAM_STALE_S", "5.0"))
STREAM_PROBESIZE = int(os.environ.get("EDGE_STREAM_PROBESIZE", "500000"))
STREAM_ANALYZE_DURATION_US = int(os.environ.get("EDGE_STREAM_ANALYZE_DURATION_US", "500000"))
STREAM_THREAD_TYPE = os.environ.get("EDGE_STREAM_THREAD_TYPE", "SLICE").strip().upper() or "SLICE"
RECONNECT_INITIAL_S = float(os.environ.get("EDGE_RECONNECT_INITIAL_S", "0.5"))
RECONNECT_MAX_S = float(os.environ.get("EDGE_RECONNECT_MAX_S", "15.0"))
RECONNECT_JITTER = float(os.environ.get("EDGE_RECONNECT_JITTER", "0.25"))

_LISTEN_LOCK = threading.Lock()
_LISTEN_ENDPOINTS: set[tuple[str, int]] = set()
_DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "rtmp": 1935, "rtmps": 443}
_WILDCARD_HOSTS = {"", "0.0.0.0", "::", "*"}
_CRED_RE = re.compile(r"(rtsp|rtsps|rtmp|rtmps|http|https)://[^/\s@]+@", re.IGNORECASE)
_QUERY_RE = re.compile(r"\?[^\s'\"()]+")
_SENSITIVE_PATH_KEY_RE = re.compile(
    r"(?i)(?:^|[/;])(token|access_token|auth|apikey|api_key|key|secret|pass|password|pwd|sig|signature|jwt)\s*([=:])"
)
_SENSITIVE_TEXT_KV_RE = re.compile(
    r"(?i)\b(token|access_token|auth|apikey|api_key|key|secret|pass|password|pwd|sig|signature|jwt)"
    r"\s*([=:])\s*(?:\"[^\"]*\"|'[^']*'|[^\s'\"&;,)]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")


class ListenConflictError(RuntimeError):
    """Two standalone RTMP listeners tried to bind the same host:port."""


def _redact_path(path: str) -> str:
    """Truncate from any sensitive key=/key: in the URL path (including after ';' or with
    an empty value before '/') through the end of the path, then strip remaining ';params'."""
    if not path:
        return ""
    m = _SENSITIVE_PATH_KEY_RE.search(path)
    if m:
        prefix = path[:m.start()]
        sep = path[m.start()] if path[m.start()] in ("/", ";") else ""
        path = prefix if sep == ";" else f"{prefix}{sep}{m.group(1)}{m.group(2)}***"
    return "/".join(seg.split(";", 1)[0] for seg in path.split("/"))


def redact_url(url: str) -> str:
    """Remove credentials, query/path tokens, params and fragments from a stream URL (P1-A10)."""
    raw = str(url or "")
    try:
        parsed = urlparse(raw)
        if not parsed.scheme:
            s = _QUERY_RE.sub("", raw).split("#", 1)[0]
            return _SENSITIVE_TEXT_KV_RE.sub(r"\1\2***", s)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        netloc = f"{host}:{port}" if port is not None else host
        safe_path = _redact_path(parsed.path)
        return urlunparse((parsed.scheme, netloc, safe_path, "", "", ""))
    except Exception:
        cleaned = _CRED_RE.sub(r"\1://", raw)
        cleaned = _QUERY_RE.sub("", cleaned).split("#", 1)[0]
        return _SENSITIVE_TEXT_KV_RE.sub(r"\1\2***", cleaned)


def _redact_text(text: str, raw_url: str = "") -> str:
    s = str(text)
    if raw_url:
        s = s.replace(raw_url, redact_url(raw_url))
    s = _CRED_RE.sub(r"\1://", s)
    s = _QUERY_RE.sub("", s)
    s = _SENSITIVE_TEXT_KV_RE.sub(r"\1\2***", s)
    s = _BEARER_RE.sub(r"\1 ***", s)
    return s


def _parse_host_port(url: str) -> tuple[str, str | None, int | None]:
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    try:
        port = parsed.port
    except ValueError as e:
        raise ValueError(f"invalid URL port in {redact_url(url)}: {e}") from None
    default_port = _DEFAULT_PORTS.get(scheme)
    return scheme, parsed.hostname, (port if port is not None else default_port)


def _endpoint_key(url: str) -> tuple[str, int]:
    scheme, host, port = _parse_host_port(url)
    norm_host = (host or "0.0.0.0").lower()
    if port is None:
        port = _DEFAULT_PORTS.get(scheme, 1935)
    return norm_host, int(port)


def _endpoints_conflict(a: tuple[str, int], b: tuple[str, int]) -> bool:
    return a[1] == b[1] and (a[0] == b[0] or a[0] in _WILDCARD_HOSTS or b[0] in _WILDCARD_HOSTS)


def probe_server(url: str, timeout_s: float = 2.0) -> tuple[bool, str | None]:
    """Check TCP reachability of the media server separately from stream publication."""
    try:
        scheme, host, port = _parse_host_port(url)
    except ValueError:
        return False, "invalid_url"
    if scheme not in _DEFAULT_PORTS:
        return True, None
    if not host or not port:
        return False, "invalid_url"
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
                         read_timeout_s: float = STREAM_READ_TIMEOUT_S,
                         probesize: int | None = STREAM_PROBESIZE,
                         analyze_duration_us: int | None = STREAM_ANALYZE_DURATION_US) -> dict[str, str]:
    """Per-instance FFmpeg demuxer options (never mutates process environment)."""
    scheme = (urlparse(url).scheme or "").lower()
    timeout_us = str(max(100_000, int(float(read_timeout_s) * 1_000_000)))
    opts: dict[str, str] = {
        "fflags": "nobuffer",
        "flags": "low_delay",
        "max_delay": "500000",
    }
    if probesize is not None and int(probesize) > 0:
        opts["probesize"] = str(max(32_768, int(probesize)))
    if analyze_duration_us is not None and int(analyze_duration_us) > 0:
        opts["analyzeduration"] = str(max(50_000, int(analyze_duration_us)))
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
        # Avoid frame-level decoder buffering (~12-24 frames on multi-core ARM/Orin);
        # SLICE threading preserves low latency while sustaining 1080p60 / 4K30 decode.
        self._stream.thread_type = STREAM_THREAD_TYPE if STREAM_THREAD_TYPE in ("SLICE", "FRAME", "AUTO") else "SLICE"
        rate = self._stream.average_rate or self._stream.guessed_rate
        self.fps = float(rate) if rate and float(rate) > 0 else None
        self._tb = self._stream.time_base
        self._read_timeout_s = max(0.2, float(timeout[1]) if isinstance(timeout, tuple) else float(timeout))
        self._demux = self._container.demux(self._stream)
        self._pending: deque = deque()

    def read(self):
        """Return ``(bgr_ndarray, pts_seconds_or_None)`` or ``None`` on EOF.
        Bounds time spent reading non-decodable packets (P1-A04)."""
        deadline = time.monotonic() + self._read_timeout_s
        while not self._pending:
            try:
                packet = next(self._demux)
            except StopIteration:
                return None
            frames = packet.decode()
            if frames:
                self._pending.extend(frames)
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("no decodable video frame within read timeout")
        frame = self._pending.popleft()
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
        self.safe_url = redact_url(self.url)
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
        self._invalid_url = False
        self._fb_supports_epoch = self._supports_expected_epoch(framebuffer)
        self._state = "idle"
        self._connected = False
        self._stale_triggered = False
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

    @staticmethod
    def _supports_expected_epoch(fb) -> bool:
        fn = getattr(fb, "set_frame", None)
        if fn is None:
            return False
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "expected_epoch" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _acquire_listen_slot(self):
        if not self.listen:
            return
        try:
            key = _endpoint_key(self.url)
        except ValueError:
            # P2-A03: invalid port/URL handled inside reconnection loop, never unhandled ValueError in start().
            self._invalid_url = True
            with self._lock:
                self.last_error = "invalid_url"
            return
        with _LISTEN_LOCK:
            for existing in _LISTEN_ENDPOINTS:
                if _endpoints_conflict(key, existing):
                    raise ListenConflictError(
                        f"RTMP listener already active on {existing[0]}:{existing[1]} "
                        f"(conflicts with {key[0]}:{key[1]})"
                    )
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
        safe_reason = _redact_text(reason, self.url)
        with self._lock:
            already_stale = self._stale_triggered
            was_connected = self._connected
            self._connected = False
            self._stale_triggered = False
            self._state = "reconnecting" if not self._stop.is_set() else "stopped"
            self.last_error = safe_reason
            self._frame_times.clear()
            notify = (not already_stale) and (was_connected or had_frame)
            if notify:
                self.stats["disconnects"] += 1
        if notify:
            self.framebuffer.new_epoch()
            if self.on_disconnect is not None:
                try:
                    self.on_disconnect(safe_reason)
                except Exception:
                    log.exception("camera %s: on_disconnect callback failed", self.camera_id)

    def _check_stale_once(self):
        """Watchdog step: invalidate epoch and fire on_disconnect ONCE when a live
        source stops producing decoded frames for >= stale_timeout_s (P1-A04)."""
        src_to_interrupt = None
        with self._lock:
            if (not self._connected or self._stale_triggered or self._stop.is_set()
                    or self._last_frame_mono is None):
                return
            if (self.monotonic() - self._last_frame_mono) < self.stale_timeout_s:
                return
            self._stale_triggered = True
            self._connected = False
            self._state = "stale"
            self.last_error = "stream_stale"
            self._frame_times.clear()
            self.stats["disconnects"] += 1
            src_to_interrupt = self._active_source
        log.warning("camera %s: stream stale after %.2fs (%s)", self.camera_id, self.stale_timeout_s, self.safe_url)
        self.framebuffer.new_epoch()
        if self.on_disconnect is not None:
            try:
                self.on_disconnect("stale")
            except Exception:
                log.exception("camera %s: on_disconnect callback failed", self.camera_id)
        # Only call an explicit thread-safe interrupt() hook; container.close() stays in run().
        interrupt = getattr(src_to_interrupt, "interrupt", None)
        if interrupt is not None:
            try:
                interrupt()
            except Exception:
                pass

    def _stale_watchdog(self, done_ev: threading.Event):
        poll = max(0.01, min(0.05, self.stale_timeout_s / 4.0))
        while not done_ev.is_set() and not self._stop.is_set():
            self._check_stale_once()
            done_ev.wait(poll)

    def run(self):
        failures = 0
        wd_done = threading.Event()
        watchdog = threading.Thread(
            target=self._stale_watchdog, args=(wd_done,), name=f"stale-{self.camera_id}", daemon=True
        )
        watchdog.start()
        try:
            while not self._stop.is_set():
                with self._lock:
                    self._state = "connecting"
                    self.stats["attempts"] += 1
                if self._invalid_url:
                    failures += 1
                    self.server_reachable = False
                    with self._lock:
                        self.stats["server_unreachable"] += 1
                        self.last_error = "invalid_url"
                        self._state = "reconnecting"
                    delay = self._next_backoff(failures)
                    log.warning("camera %s: invalid stream URL (%s), retry in %.2fs",
                                self.camera_id, self.safe_url, delay)
                    self._stop.wait(delay)
                    continue
                if self._probe is not None:
                    server_ok, probe_err = self._probe(self.url, min(2.0, self.open_timeout_s))
                    self.server_reachable = server_ok
                    if not server_ok:
                        failures += 1
                        safe_probe = _redact_text(probe_err or "server_unreachable", self.url)
                        with self._lock:
                            self.stats["server_unreachable"] += 1
                            self.last_error = safe_probe
                            self._state = "reconnecting"
                        delay = self._next_backoff(failures)
                        log.warning("camera %s: media server unreachable (%s), retry in %.2fs",
                                    self.camera_id, safe_probe, delay)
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
                    if self._stop.is_set():
                        break
                    with self._lock:
                        self._active_source = source
                        self._stale_triggered = False
                        self.fps = getattr(source, "fps", None)
                        self.stats["connections"] += 1
                        if self.stats["connections"] > 1:
                            self.stats["reconnects"] += 1
                    # New connection starts a fresh stream epoch before publishing frames.
                    conn_epoch = self.framebuffer.new_epoch()
                    while not self._stop.is_set():
                        item = source.read()
                        if self._stop.is_set():
                            break
                        if self._stale_triggered:
                            disconnect_reason = "stale"
                            break
                        if item is None:
                            disconnect_reason = "eof"
                            break
                        frame, pts = item
                        if frame is None:
                            disconnect_reason = "empty_frame"
                            break
                        if self._stop.is_set() or self._stale_triggered:
                            disconnect_reason = "stale" if self._stale_triggered else "stopped"
                            break
                        # P1-A04: guard against stale watchdog firing during slow JPEG encoding.
                        if self._fb_supports_epoch:
                            meta = self.framebuffer.set_frame(frame, self.fps, pts=pts, expected_epoch=conn_epoch)
                            if meta is None:
                                disconnect_reason = "stale"
                                break
                            conn_epoch = meta.stream_epoch
                        else:
                            self.framebuffer.set_frame(frame, self.fps, pts=pts)
                        now = self.monotonic()
                        with self._lock:
                            if self._stale_triggered or self._stop.is_set():
                                disconnect_reason = "stale" if self._stale_triggered else "stopped"
                                break
                            was_down = not self._connected
                            self._connected = True
                            self._state = "connected"
                            self._last_frame_mono = now
                            self._frame_times.append(now)
                            self.last_error = None
                            self.stats["frames"] += 1
                        if was_down:
                            log.info("camera %s: stream active (%s)", self.camera_id, self.safe_url)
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
                        disconnect_reason = _redact_text(f"read_error: {type(e).__name__}: {e}", self.url)[:200]
                        with self._lock:
                            self.stats["read_errors"] += 1
                    log.warning("camera %s: stream %s (%s)", self.camera_id, disconnect_reason, self.safe_url)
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
            wd_done.set()
            watchdog.join(timeout=0.5)
            self._release_listen_slot()
            with self._lock:
                self._connected = False
                self._state = "stopped"

    def metrics(self) -> dict:
        with self._lock:
            return dict(
                url=self.safe_url,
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
