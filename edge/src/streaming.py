"""Per-camera RTSP/RTMP capture via PyAV with isolated options and bounded backoff."""
import logging
import os
import threading
import time
from collections import deque
from urllib.parse import urlsplit, urlunsplit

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
RECONNECT_MAX_S = float(os.environ.get("EDGE_RECONNECT_MAX_S", "10.0"))


def redact_url(url: str) -> str:
    """Strip credentials, query string and fragment before logging."""
    raw = str(url or "")
    try:
        parts = urlsplit(raw)
        if not parts.scheme:
            return raw.split("?", 1)[0].split("#", 1)[0]
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            netloc = f"{host}:{parts.port}" if parts.port is not None else host
        except ValueError:
            netloc = host
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return "<redacted>"


def build_ffmpeg_options(url: str, *, transport: str = RTSP_TRANSPORT, listen: bool = False,
                         read_timeout_s: float = STREAM_READ_TIMEOUT_S,
                         probesize: int | None = STREAM_PROBESIZE,
                         analyze_duration_us: int | None = STREAM_ANALYZE_DURATION_US) -> dict[str, str]:
    """Per-instance FFmpeg demuxer options (never sets global OPENCV_FFMPEG_CAPTURE_OPTIONS)."""
    scheme = (urlsplit(url).scheme or "").lower()
    timeout_us = str(max(100_000, int(float(read_timeout_s) * 1_000_000)))
    opts: dict[str, str] = {"fflags": "nobuffer", "flags": "low_delay", "max_delay": "500000"}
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


class _PyAVSource:
    def __init__(self, url: str, options: dict[str, str], timeout: tuple[float, float]):
        self._container = av.open(url, mode="r", options=options, timeout=timeout)
        if not self._container.streams.video:
            self.close()
            raise RuntimeError("stream has no video track")
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = STREAM_THREAD_TYPE if STREAM_THREAD_TYPE in ("SLICE", "FRAME", "AUTO") else "SLICE"
        rate = self._stream.average_rate or self._stream.guessed_rate
        self.fps = float(rate) if rate and float(rate) > 0 else None
        self._tb = self._stream.time_base
        self._demux = self._container.demux(self._stream)
        self._pending: deque = deque()

    def read(self):
        while not self._pending:
            try:
                pkt = next(self._demux)
            except StopIteration:
                return None
            frames = pkt.decode()
            if frames:
                self._pending.extend(frames)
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
    return _PyAVSource(url, options, timeout)


class StreamCapture:
    """Single-thread capture loop for one camera with bounded exponential reconnect."""

    def __init__(self, framebuffer: FrameBuffer, url: str, *, camera_id: int | None = None,
                 transport: str = RTSP_TRANSPORT, listen: bool = False,
                 open_timeout_s: float = STREAM_OPEN_TIMEOUT_S, read_timeout_s: float = STREAM_READ_TIMEOUT_S,
                 stale_timeout_s: float = STREAM_STALE_S, backoff_initial_s: float = RECONNECT_INITIAL_S,
                 backoff_max_s: float = RECONNECT_MAX_S, on_disconnect=None, opener=None,
                 monotonic=time.monotonic):
        self.framebuffer = framebuffer
        self.url, self.safe_url = str(url), redact_url(str(url))
        self.camera_id = framebuffer.camera_id if camera_id is None else camera_id
        self.transport, self.listen = str(transport), bool(listen)
        self.open_timeout_s = max(0.1, float(open_timeout_s))
        self.read_timeout_s = max(0.1, float(read_timeout_s))
        self.stale_timeout_s = max(0.2, float(stale_timeout_s))
        self.backoff_initial_s = max(0.01, float(backoff_initial_s))
        self.backoff_max_s = max(self.backoff_initial_s, float(backoff_max_s))
        self.on_disconnect = on_disconnect
        self._opener = opener or open_pyav_source
        self.monotonic = monotonic
        self.options = build_ffmpeg_options(self.url, transport=self.transport, listen=self.listen,
                                            read_timeout_s=self.read_timeout_s)
        self.fps = None
        self.last_error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._active = None
        self._connected = False
        self._last_frame_mono = None
        self.stats = dict(attempts=0, connections=0, disconnects=0, frames=0, errors=0)
        self.thread = threading.Thread(target=self.run, name=f"capture-{self.camera_id}", daemon=True)

    @property
    def streaming(self) -> bool:
        if self._stop.is_set():
            return False
        with self._lock:
            if not self._connected or self._last_frame_mono is None:
                return False
            return (self.monotonic() - self._last_frame_mono) < self.stale_timeout_s

    def start(self) -> None:
        self._stop.clear()
        self.thread.start()

    def stop(self, timeout: float | None = 5.0) -> bool:
        self._stop.set()
        with self._lock:
            src, self._connected = self._active, False
        if src is not None:
            interrupt = getattr(src, "interrupt", None)
            if callable(interrupt):
                try:
                    interrupt()
                except Exception:
                    pass
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout)
        return not self.thread.is_alive()

    def run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            source, had_frame, reason = None, False, "eof"
            self.stats["attempts"] += 1
            try:
                source = self._opener(self.url, dict(self.options), (self.open_timeout_s, self.read_timeout_s))
                if self._stop.is_set():
                    break
                with self._lock:
                    self._active = source
                    self.fps = getattr(source, "fps", None)
                    self.stats["connections"] += 1
                self.framebuffer.new_epoch()
                while not self._stop.is_set():
                    item = source.read()
                    if self._stop.is_set() or item is None:
                        break
                    bgr, pts = item
                    if bgr is None:
                        reason = "empty_frame"
                        break
                    self.framebuffer.set_frame(bgr, self.fps, pts=pts)
                    with self._lock:
                        self._connected = True
                        self._last_frame_mono = self.monotonic()
                        self.last_error = None
                        self.stats["frames"] += 1
                    had_frame, failures = True, 0
            except Exception as e:
                if self._stop.is_set():
                    break
                reason = f"{type(e).__name__}: {str(e).replace(self.url, self.safe_url)}"[:160]
                self.stats["errors"] += 1
                log.warning("camera %s: stream error (%s) on %s", self.camera_id, reason, self.safe_url)
            finally:
                with self._lock:
                    self._active = None
                    was_live = self._connected
                    self._connected = False
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        pass
            if self._stop.is_set():
                break
            self.last_error = reason
            if was_live or had_frame:
                self.stats["disconnects"] += 1
                self.framebuffer.new_epoch()
                if self.on_disconnect is not None:
                    try:
                        self.on_disconnect(reason)
                    except Exception:
                        log.exception("camera %s: on_disconnect failed", self.camera_id)
            failures += 1
            delay = min(self.backoff_max_s, self.backoff_initial_s * (2 ** min(failures - 1, 10)))
            self._stop.wait(delay)


class RTMPServer(StreamCapture):
    """Standalone RTMP listener alias with isolated per-instance options."""

    def __init__(self, framebuffer: FrameBuffer, url: str = "rtmp://0.0.0.0:1935/live/stream", **kwargs):
        kwargs.setdefault("listen", True)
        super().__init__(framebuffer, url, **kwargs)
