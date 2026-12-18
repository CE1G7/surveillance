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
STREAM_OPEN_TIMEOUT_S, STREAM_READ_TIMEOUT_S, STREAM_STALE_S = 3.0, 3.0, 5.0
STREAM_PROBESIZE, STREAM_ANALYZE_DURATION_US, STREAM_THREAD_TYPE = 500_000, 500_000, "SLICE"
RECONNECT_INITIAL_S, RECONNECT_MAX_S = 0.5, 10.0


def redact_url(url: str) -> str:
    """Strip credentials, query string and fragment before logging."""
    raw = str(url or "")
    try:
        p = urlsplit(raw)
        if not p.scheme:
            return raw.split("?", 1)[0].split("#", 1)[0]
        host = f"[{p.hostname}]" if ":" in (p.hostname or "") and not p.hostname.startswith("[") else (p.hostname or "")
        return urlunsplit((p.scheme, f"{host}:{p.port}" if p.port is not None else host, p.path, "", ""))
    except Exception:
        return "<redacted>"


def build_ffmpeg_options(url: str, *, transport: str = RTSP_TRANSPORT, listen: bool = False,
                         read_timeout_s: float = STREAM_READ_TIMEOUT_S) -> dict[str, str]:
    """Per-instance FFmpeg demuxer options (never mutates global env)."""
    scheme = (urlsplit(url).scheme or "").lower()
    timeout_us = str(max(100_000, int(float(read_timeout_s) * 1_000_000)))
    opts = {
        "fflags": "nobuffer", "flags": "low_delay", "max_delay": "500000",
        "probesize": str(STREAM_PROBESIZE), "analyzeduration": str(STREAM_ANALYZE_DURATION_US),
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


class _PyAVSource:
    def __init__(self, url: str, options: dict[str, str], timeout: tuple[float, float]):
        self._container = av.open(url, mode="r", options=options, timeout=timeout)
        if not self._container.streams.video:
            self.close()
            raise RuntimeError("stream has no video track")
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = STREAM_THREAD_TYPE
        rate = self._stream.average_rate or self._stream.guessed_rate
        self.fps = float(rate) if rate and float(rate) > 0 else None
        self._tb, self._demux, self._pending = self._stream.time_base, self._container.demux(self._stream), deque()

    def read(self):
        while not self._pending:
            try:
                self._pending.extend(next(self._demux).decode())
            except StopIteration:
                return None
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


class StreamCapture:
    """Single-thread capture loop for one camera with bounded exponential reconnect."""

    def __init__(self, framebuffer: FrameBuffer, url: str, *, camera_id: int | None = None,
                 transport: str = RTSP_TRANSPORT, listen: bool = False,
                 backoff_initial_s: float = RECONNECT_INITIAL_S, backoff_max_s: float = RECONNECT_MAX_S,
                 on_disconnect=None, opener=None, monotonic=time.monotonic):
        self.framebuffer, self.url, self.safe_url = framebuffer, str(url), redact_url(str(url))
        self.camera_id = framebuffer.camera_id if camera_id is None else camera_id
        self.listen = bool(listen)
        self.backoff_initial_s, self.backoff_max_s = max(0.01, float(backoff_initial_s)), max(0.01, float(backoff_max_s))
        self.on_disconnect, self._opener, self.monotonic = on_disconnect, opener or _PyAVSource, monotonic
        self.options = build_ffmpeg_options(self.url, transport=str(transport), listen=self.listen)
        self.fps = self._active = self._last_frame_mono = None
        self._connected, self._lock, self._stop = False, threading.Lock(), threading.Event()
        self.stats = dict(attempts=0, connections=0, disconnects=0, frames=0, errors=0)
        self.thread = threading.Thread(target=self.run, name=f"capture-{self.camera_id}", daemon=True)

    @property
    def streaming(self) -> bool:
        with self._lock:
            return (not self._stop.is_set() and self._connected and self._last_frame_mono is not None
                    and (self.monotonic() - self._last_frame_mono) < STREAM_STALE_S)

    def start(self) -> None:
        self._stop.clear()
        self.thread.start()

    def stop(self, timeout: float | None = 5.0) -> bool:
        self._stop.set()
        with self._lock:
            src, self._connected = self._active, False
        if callable(interrupt := getattr(src, "interrupt", None)):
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
                source = self._opener(self.url, dict(self.options), (STREAM_OPEN_TIMEOUT_S, STREAM_READ_TIMEOUT_S))
                if self._stop.is_set():
                    break
                with self._lock:
                    self._active, self.fps = source, getattr(source, "fps", None)
                    self.stats["connections"] += 1
                self.framebuffer.new_epoch()
                while not self._stop.is_set() and (item := source.read()) is not None:
                    bgr, pts = item
                    if bgr is None:
                        break
                    self.framebuffer.set_frame(bgr, self.fps, pts=pts)
                    with self._lock:
                        self._connected, self._last_frame_mono = True, self.monotonic()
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
                    self._active, was_live, self._connected = None, self._connected, False
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        pass
            if self._stop.is_set():
                break
            if was_live or had_frame:
                self.stats["disconnects"] += 1
                self.framebuffer.new_epoch()
                if self.on_disconnect is not None:
                    try:
                        self.on_disconnect(reason)
                    except Exception:
                        log.exception("camera %s: on_disconnect failed", self.camera_id)
            failures += 1
            self._stop.wait(min(self.backoff_max_s, self.backoff_initial_s * (2 ** min(failures - 1, 10))))


class RTMPServer(StreamCapture):
    """Standalone RTMP listener alias with isolated per-instance options."""

    def __init__(self, framebuffer: FrameBuffer, url: str = "rtmp://0.0.0.0:1935/live/stream", **kwargs):
        kwargs.setdefault("listen", True)
        super().__init__(framebuffer, url, **kwargs)
