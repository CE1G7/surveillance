"""MP4 clips from persisted recordings: bounded, incremental and validated.

* :class:`Encoder` is the single encoding consumer. Admission is explicit, by jobs
  (queued + running) *and* by input bytes, so a slow encoder can never grow an
  unbounded queue: refused work simply stays on disk, sealed, until there is room.
* :func:`encode_clip` decodes one JPEG at a time, draws its boxes on that ephemeral
  decoded image and writes it straight into a temporary MP4. No list of BGR frames
  is ever built and the output is never held in memory.
* Timestamps come from the monotonic capture time of every frame with an explicit
  1/90000 time base, so variable frame rates, 29.97 fps, dropped frames and wall
  clock jumps keep exact PTS and duration. Packet durations are set explicitly and
  B-frames are disabled so the container duration is the captured one.
* Output is H.264 ``yuv420p`` with even dimensions and ``moov`` before ``mdat``
  (``+faststart``: progressive playback and HTTP Range). The file is closed, fsynced
  and decoded back before it may be published.
* Backends are pluggable (3A registers the hardware one). A backend failure falls
  back explicitly to ``libx264``, logged and counted; a bad input frame is skipped
  and counted without aborting the clip.
"""
import hashlib
import logging
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

log = logging.getLogger(__name__)

TIME_BASE = Fraction(1, 90000)
MAX_ENCODE_JOBS = int(os.environ.get("MAX_ENCODE_JOBS", "4"))
MAX_ENCODE_BYTES = int(os.environ.get("MAX_ENCODE_BYTES", str(256 * 1024**2)))
ENCODE_PRESET = os.environ.get("ENCODE_PRESET", "veryfast")
ENCODE_CRF = os.environ.get("ENCODE_CRF", "23")
ENCODE_THREADS = os.environ.get("ENCODE_THREADS", "2")  # leave the cores to capture and inference
ENCODER_HW_BITRATE = int(os.environ.get("ENCODER_HW_BITRATE", "4000000"))
ENCODER_HW_IFRAMEINTERVAL = int(os.environ.get("ENCODER_HW_IFRAMEINTERVAL", "30"))
ENCODER_HW_TIMEOUT_S = float(os.environ.get("ENCODER_HW_TIMEOUT_S", "10.0"))
ENCODER_GST_MUX = os.environ.get("ENCODER_GST_MUX", "auto").strip().lower()
BOX_COLOR = (255, 0, 0)  # blue in BGR, as the previous clips
BOX_THICKNESS = 2
SOFTWARE = "libx264"
HARDWARE = "nvv4l2h264enc"
MIN_HW_DIM = 48  # NVENC hardware encoder minimum safe frame dimension


class EncodeError(Exception):
    """This input cannot become a valid clip (no decodable frame, invalid output...)."""


class BackendError(EncodeError):
    """The backend itself failed: the next backend may still succeed."""


@dataclass(frozen=True)
class ClipFrame:
    """One persisted frame of a recording: where its JPEG is and what to draw on it."""
    source: object                 # Path of the JPEG file, or its bytes
    t: float | None = None         # monotonic capture time in seconds
    boxes: tuple | None = None     # ((x1, y1, x2, y2), ...) or None when not analysed

    def load(self) -> bytes:
        if isinstance(self.source, (bytes, bytearray, memoryview)):
            return bytes(self.source)
        return Path(self.source).read_bytes()


@dataclass
class ClipResult:
    path: Path
    size: int
    sha256: str
    frames: int
    width: int
    height: int
    duration: float
    backend: str
    fallback_from: tuple = ()
    corrupt: int = 0
    resized: int = 0
    pts_adjusted: int = 0
    encode_ms: float = 0.0

    def info(self) -> dict:
        return {"size": self.size, "sha256": self.sha256}


# --- drawing --------------------------------------------------------------------------

def draw_boxes(image, boxes, color=BOX_COLOR, thickness=BOX_THICKNESS):
    """Draw on ``image`` itself: only ever call it on an ephemeral copy."""
    for b in boxes or ():
        x1, y1, x2, y2 = (int(round(float(v))) for v in b[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=thickness)
    return image


def paint(image, boxes):
    """A copy of ``image`` with ``boxes`` drawn; the original is never modified."""
    return draw_boxes(image.copy(), boxes)


def even_size(width, height, scale=1.0):
    w, h = max(2, int(width * scale)), max(2, int(height * scale))
    return w - w % 2, h - h % 2


# --- backends -------------------------------------------------------------------------------

class _PyAVWriter:
    def __init__(self, path, codec, width, height, rate, options):
        self.path = Path(path)
        try:
            self.container = av.open(str(self.path), mode="w", format="mp4",
                                     options={"movflags": "+faststart"})
            self.stream = self.container.add_stream(codec, rate=rate, options=options)
            self.stream.width, self.stream.height = width, height
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = TIME_BASE
        except (av.error.FFmpegError, ValueError, TypeError) as e:
            self.abort()
            raise BackendError(f"{codec} unavailable: {type(e).__name__}: {e}") from None
        self._durations = {}

    def _mux(self, packets):
        for packet in packets:
            duration = self._durations.pop(packet.pts, None)
            if duration:
                packet.duration = duration
            self.container.mux(packet)

    def write(self, bgr, pts, duration):
        try:
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts, frame.time_base = pts, TIME_BASE
            self._durations[pts] = duration
            self._mux(self.stream.encode(frame))
        except (av.error.FFmpegError, ValueError) as e:
            raise BackendError(f"encode failed: {type(e).__name__}: {e}") from None

    def close(self):
        try:
            self._mux(self.stream.encode())
            self.container.close()
        except (av.error.FFmpegError, ValueError) as e:
            raise BackendError(f"finalise failed: {type(e).__name__}: {e}") from None

    def abort(self):
        container = getattr(self, "container", None)
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


class PyAVBackend:
    """A PyAV/FFmpeg encoder. ``libx264`` is the validated software reference (0C)."""

    def __init__(self, name=SOFTWARE, codec=SOFTWARE, options=None):
        self.name = name
        self.codec = codec
        self.options = dict(options if options is not None else
                            {"preset": ENCODE_PRESET, "crf": ENCODE_CRF, "threads": ENCODE_THREADS,
                             "bf": "0"})

    def open(self, path, width, height, rate):
        return _PyAVWriter(path, self.codec, width, height, rate, self.options)


_GST_LOCK = threading.Lock()
_GST_MOD = None


def _load_gst():
    """Import and initialise PyGObject GStreamer lazily (never at module import time)."""
    global _GST_MOD
    if _GST_MOD is not None:
        return _GST_MOD
    with _GST_LOCK:
        if _GST_MOD is not None:
            return _GST_MOD
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
            Gst.init(None)
        except Exception as e:
            raise BackendError(f"GStreamer unavailable: {type(e).__name__}: {e}") from None
        _GST_MOD = Gst
        return _GST_MOD


def _gst_make(Gst, factory_name, name=None):
    elem = Gst.ElementFactory.make(factory_name, name)
    if elem is None:
        raise BackendError(f"GStreamer plugin {factory_name!r} is not installed")
    return elem


def _gst_set_if_supported(elem, prop, value):
    if elem.find_property(prop) is not None:
        elem.set_property(prop, value)


def _gst_check_bus(Gst, bus, context):
    msg = bus.pop_filtered(Gst.MessageType.ERROR)
    if msg is not None:
        err, dbg = msg.parse_error()
        raise BackendError(f"GStreamer {context}: {err} ({dbg})")


def _ticks_to_ns(ticks: int) -> int:
    return int(round(int(ticks) * 1_000_000_000 / 90000))


def _remux_annexb_to_mp4(h264_path: Path, out_path: Path, timeline_ticks: list[tuple[int, int]]):
    """Stream-copy Annex-B H.264 encoded by NVENC into a progressive MP4 (+faststart)
    with exact 1/90000 PTS and durations — zero software re-encoding."""
    if not h264_path.exists() or h264_path.stat().st_size == 0:
        raise BackendError("NVENC produced no H.264 bitstream")
    try:
        with av.open(str(h264_path), mode="r", format="h264") as inp:
            if not inp.streams.video:
                raise BackendError("NVENC H.264 bitstream has no video stream")
            in_stream = inp.streams.video[0]
            with av.open(str(out_path), mode="w", format="mp4", options={"movflags": "+faststart"}) as out:
                out_stream = out.add_stream_from_template(in_stream)
                out_stream.time_base = TIME_BASE
                muxed = 0
                for packet in inp.demux(in_stream):
                    if packet.size <= 0:
                        continue
                    if muxed >= len(timeline_ticks):
                        raise BackendError(f"NVENC produced more packets than frames ({len(timeline_ticks)})")
                    pts, duration = timeline_ticks[muxed]
                    packet.stream = out_stream
                    packet.pts = pts
                    packet.dts = pts
                    packet.duration = duration
                    packet.time_base = TIME_BASE
                    out.mux(packet)
                    muxed += 1
        if muxed != len(timeline_ticks):
            raise BackendError(f"NVENC produced {muxed} packets for {len(timeline_ticks)} frames")
    except BackendError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as e:
        raise BackendError(f"NVENC remux failed: {type(e).__name__}: {e}") from None


class _GstNVENCWriter:
    """Hardware H.264 writer backed by Jetson ``nvvidconv`` + ``nvv4l2h264enc``.

    Supports two validated muxing routes:
    * ``direct``: ``appsrc → nvvidconv → NV12(NVMM) → nvv4l2h264enc → h264parse → qtmux(faststart) → filesink``
    * ``remux``: ``appsrc → nvvidconv → NV12(NVMM) → nvv4l2h264enc → appsink`` streamed to a
      temporary ``.h264`` file (bounded RAM) and stream-copied into ``+faststart`` MP4 via PyAV.
    """

    def __init__(self, Gst, path, width, height, *, mode, bitrate, iframeinterval, timeout_s):
        self.Gst = Gst
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.mode = mode
        self.timeout_s = max(0.01, float(timeout_s))
        self._deadline = time.monotonic() + self.timeout_s
        self._h264_tmp = self.path.with_suffix(self.path.suffix + ".h264.tmp") if mode == "remux" else None
        self._faststart_tmp = self.path.with_suffix(self.path.suffix + ".qtmux.tmp") if mode == "direct" else None
        self._h264_fh = None
        self._timeline: list[tuple[int, int]] = []
        self._pipe = None
        self._src = None
        self._sink = None
        self._bus = None
        self._closed = False
        try:
            self._build(bitrate, iframeinterval)
        except BackendError:
            self.abort()
            raise
        except Exception as e:
            self.abort()
            raise BackendError(f"GStreamer NVENC init failed: {type(e).__name__}: {e}") from None
        except BaseException:
            self.abort()
            raise

    def _build(self, bitrate, iframeinterval):
        Gst = self.Gst
        if self.width < MIN_HW_DIM or self.height < MIN_HW_DIM:
            raise BackendError(f"frame {self.width}x{self.height} below NVENC minimum {MIN_HW_DIM}px")
        pipe = Gst.Pipeline.new(None)
        if pipe is None:
            raise BackendError("GStreamer Pipeline.new returned None")
        # P2-A01: register pipeline immediately so abort() always transitions it to NULL on any error.
        self._pipe = pipe
        src = _gst_make(Gst, "appsrc", "src")
        conv = _gst_make(Gst, "nvvidconv", "conv")
        nvmm_caps = _gst_make(Gst, "capsfilter", "nvmm_caps")
        enc = _gst_make(Gst, "nvv4l2h264enc", "enc")
        h264_caps = _gst_make(Gst, "capsfilter", "h264_caps")

        src.set_property("is-live", False)
        src.set_property("format", Gst.Format.TIME)
        src.set_property("block", True)
        _gst_set_if_supported(src, "max-bytes", 16 * 1024 * 1024)
        src.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=BGRx,width={self.width},height={self.height},framerate=0/1"
        ))
        nvmm_caps.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw(memory:NVMM),format=NV12,width={self.width},height={self.height}"
        ))
        _gst_set_if_supported(enc, "bitrate", int(bitrate))
        _gst_set_if_supported(enc, "insert-sps-pps", True)
        _gst_set_if_supported(enc, "copy-timestamp", True)
        _gst_set_if_supported(enc, "num-B-Frames", 0)
        _gst_set_if_supported(enc, "iframeinterval", int(iframeinterval))
        _gst_set_if_supported(enc, "maxperf-enable", True)
        h264_caps.set_property("caps", Gst.Caps.from_string(
            "video/x-h264,stream-format=byte-stream,alignment=au"
        ))

        if self.mode == "direct":
            parser = _gst_make(Gst, "h264parse", "parse")
            avc_caps = _gst_make(Gst, "capsfilter", "avc_caps")
            avc_caps.set_property("caps", Gst.Caps.from_string(
                "video/x-h264,stream-format=avc,alignment=au"
            ))
            mux = Gst.ElementFactory.make("qtmux", "mux") or Gst.ElementFactory.make("mp4mux", "mux")
            if mux is None:
                raise BackendError("neither qtmux nor mp4mux is available")
            _gst_set_if_supported(mux, "faststart", True)
            if self._faststart_tmp is not None:
                _gst_set_if_supported(mux, "faststart-file", str(self._faststart_tmp))
            filesink = _gst_make(Gst, "filesink", "filesink")
            filesink.set_property("location", str(self.path))
            elems = [src, conv, nvmm_caps, enc, h264_caps, parser, avc_caps, mux, filesink]
            sink = None
        else:
            sink = _gst_make(Gst, "appsink", "sink")
            sink.set_property("sync", False)
            sink.set_property("max-buffers", 32)
            sink.set_property("drop", False)
            elems = [src, conv, nvmm_caps, enc, h264_caps, sink]
            self._h264_fh = open(self._h264_tmp, "wb")

        for elem in elems:
            pipe.add(elem)
        for a, b in zip(elems, elems[1:]):
            if not a.link(b):
                raise BackendError(f"GStreamer link failed: {a.get_name()} -> {b.get_name()}")

        bus = pipe.get_bus()
        self._src, self._sink, self._bus = src, sink, bus
        ret = pipe.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            _gst_check_bus(Gst, bus, "start")
            raise BackendError("GStreamer NVENC pipeline failed to enter PLAYING state")

    def _emit_bounded(self, signal: str, *args, elem=None):
        """Invoke ``elem.emit(...)`` (default appsrc) bounded by ``self._deadline``; on timeout,
        immediately tear down the pipeline and raise BackendError (P1-A09)."""
        target = self._src if elem is None else elem
        slack = min(0.004, 0.08 * self.timeout_s)
        rem = (self._deadline - slack) - time.monotonic()
        if rem <= 0:
            self._teardown_pipe()
            raise BackendError(f"NVENC {signal} timed out after {self.timeout_s:.2f}s")
        box = []
        err = []
        done = threading.Event()

        def _do():
            try:
                box.append(target.emit(signal, *args))
            except BaseException as e:
                err.append(e)
            finally:
                done.set()

        th = threading.Thread(target=_do, name="nvenc-emit", daemon=True)
        th.start()
        if not done.wait(timeout=rem):
            self._teardown_pipe()
            raise BackendError(f"NVENC {signal} timed out after {self.timeout_s:.2f}s")
        if err:
            raise err[0]
        return box[0]

    def _drain_appsink(self, timeout_ns=0) -> bool:
        pulled = False
        slack = min(0.004, 0.08 * self.timeout_s)
        while True:
            rem = (self._deadline - slack) - time.monotonic()
            if rem <= 0:
                raise BackendError(f"NVENC drain timed out after {self.timeout_s:.2f}s")
            wait_ns = min(int(timeout_ns), max(0, int(rem * 1_000_000_000))) if timeout_ns else 0
            sample = self._emit_bounded("try-pull-sample", wait_ns, elem=self._sink)
            if sample is None:
                break
            pulled = True
            buf = sample.get_buffer()
            ok, info = buf.map(self.Gst.MapFlags.READ)
            if not ok:
                raise BackendError("failed to map NVENC output buffer")
            try:
                self._h264_fh.write(info.data)
            finally:
                buf.unmap(info)
            if timeout_ns:
                break
        return pulled

    def write(self, bgr, pts, duration):
        Gst = self.Gst
        try:
            bgrx = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
            raw = bgrx.tobytes()
            buf = Gst.Buffer.new_allocate(None, len(raw), None)
            buf.fill(0, raw)
            buf.pts = _ticks_to_ns(pts)
            buf.duration = max(1, _ticks_to_ns(duration))
            ret = self._emit_bounded("push-buffer", buf)
            if ret != Gst.FlowReturn.OK:
                _gst_check_bus(Gst, self._bus, "push-buffer")
                raise BackendError(f"appsrc push-buffer failed ({ret})")
            self._timeline.append((int(pts), int(duration)))
            if self._sink is not None:
                self._drain_appsink(0)
            _gst_check_bus(Gst, self._bus, "write")
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"NVENC write failed: {type(e).__name__}: {e}") from None

    def close(self):
        Gst = self.Gst
        try:
            ret = self._emit_bounded("end-of-stream")
            if ret != Gst.FlowReturn.OK:
                raise BackendError(f"appsrc end-of-stream failed ({ret})")
            slack = min(0.004, 0.08 * self.timeout_s)
            deadline = self._deadline - slack
            if self._sink is not None:
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise BackendError(f"NVENC EOS timed out after {self.timeout_s:.1f}s")
                    poll_ns = min(5_000_000, max(1, int(rem * 1_000_000_000)))
                    if self._drain_appsink(poll_ns):
                        if time.monotonic() >= deadline:
                            raise BackendError(f"NVENC EOS timed out after {self.timeout_s:.1f}s")
                        continue
                    _gst_check_bus(Gst, self._bus, "eos")
                    if self._sink.get_property("eos"):
                        break
                    msg = self._bus.pop_filtered(Gst.MessageType.EOS)
                    if msg is not None:
                        if time.monotonic() < deadline:
                            self._drain_appsink(0)
                        break
                    if time.monotonic() >= deadline:
                        raise BackendError(f"NVENC EOS timed out after {self.timeout_s:.1f}s")
            else:
                rem = max(0.0, deadline - time.monotonic())
                wait_ns = max(1, int(rem * 1_000_000_000))
                msg = self._bus.timed_pop_filtered(wait_ns, Gst.MessageType.EOS | Gst.MessageType.ERROR)
                if msg is None:
                    raise BackendError(f"NVENC direct mux EOS timed out after {self.timeout_s:.1f}s")
                if msg.type == Gst.MessageType.ERROR:
                    err, dbg = msg.parse_error()
                    raise BackendError(f"GStreamer direct mux error: {err} ({dbg})")
        finally:
            self._teardown_pipe()
            if self._h264_fh is not None:
                try:
                    self._h264_fh.flush()
                    self._h264_fh.close()
                finally:
                    self._h264_fh = None
            if self._faststart_tmp is not None:
                self._faststart_tmp.unlink(missing_ok=True)
        if self.mode == "remux":
            try:
                _remux_annexb_to_mp4(self._h264_tmp, self.path, self._timeline)
            finally:
                if self._h264_tmp is not None:
                    self._h264_tmp.unlink(missing_ok=True)
        self._closed = True

    def _teardown_pipe(self):
        pipe, self._pipe = self._pipe, None
        if pipe is None:
            return
        # P1-A09: bound pipe.set_state(NULL) so a hung GStreamer teardown never blows the timeout budget.
        done = threading.Event()

        def _null():
            try:
                pipe.set_state(self.Gst.State.NULL)
            except Exception:
                pass
            finally:
                done.set()

        th = threading.Thread(target=_null, name="nvenc-null", daemon=True)
        th.start()
        rem = self._deadline - time.monotonic()
        # Only wait when budget remains; never add extra wait past an exhausted timeout (P1-A09).
        if rem > 0.002:
            done.wait(timeout=min(0.02, rem - 0.002))

    def abort(self):
        self._teardown_pipe()
        if self._h264_fh is not None:
            try:
                self._h264_fh.close()
            except Exception:
                pass
            self._h264_fh = None
        if self._h264_tmp is not None:
            self._h264_tmp.unlink(missing_ok=True)
        if self._faststart_tmp is not None:
            self._faststart_tmp.unlink(missing_ok=True)


class GStreamerNVENCBackend:
    """Jetson hardware H.264 encoder via GStreamer ``nvvidconv`` + ``nvv4l2h264enc`` (3A).

    Selects ``direct`` muxing (``h264parse -> qtmux``) when ``h264parse`` is installed
    (e.g. inside ``Dockerfile.jetson``) and ``remux`` (``appsink`` -> PyAV stream-copy
    ``+faststart``, zero software re-encode) when ``h264parse`` is absent on the host.
    Any unavailability or runtime error raises :class:`BackendError`, triggering explicit
    fallback to ``libx264``.
    """

    def __init__(self, name=HARDWARE, *, mode=None, bitrate=ENCODER_HW_BITRATE,
                 iframeinterval=ENCODER_HW_IFRAMEINTERVAL, timeout_s=ENCODER_HW_TIMEOUT_S,
                 gst_loader=_load_gst, writer_factory=_GstNVENCWriter):
        self.name = name
        self.mode = (mode or ENCODER_GST_MUX or "auto").strip().lower()
        self.bitrate = int(bitrate)
        self.iframeinterval = int(iframeinterval)
        self.timeout_s = float(timeout_s)
        self._gst_loader = gst_loader
        self._writer_factory = writer_factory
        self.last_route = None

    def resolve_mode(self, Gst) -> str:
        if self.mode not in ("auto", "direct", "remux"):
            raise BackendError(f"invalid ENCODER_GST_MUX={self.mode!r} (use auto|direct|remux)")
        for req in ("appsrc", "nvvidconv", "nvv4l2h264enc"):
            if Gst.ElementFactory.find(req) is None:
                raise BackendError(f"GStreamer hardware plugin {req!r} missing")
        has_direct = (Gst.ElementFactory.find("h264parse") is not None
                      and (Gst.ElementFactory.find("qtmux") is not None
                           or Gst.ElementFactory.find("mp4mux") is not None))
        has_remux = Gst.ElementFactory.find("appsink") is not None
        if self.mode == "direct":
            if not has_direct:
                raise BackendError("direct GStreamer mux requested but h264parse/qtmux missing")
            return "direct"
        if self.mode == "remux":
            if not has_remux:
                raise BackendError("remux GStreamer mode requested but appsink missing")
            return "remux"
        if has_direct:
            return "direct"
        if has_remux:
            return "remux"
        raise BackendError("neither h264parse+qtmux nor appsink available")

    def open(self, path, width, height, rate):
        try:
            Gst = self._gst_loader()
            route = self.resolve_mode(Gst)
            self.last_route = route
            return self._writer_factory(
                Gst, path, width, height,
                mode=route, bitrate=self.bitrate, iframeinterval=self.iframeinterval,
                timeout_s=self.timeout_s,
            )
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"GStreamer NVENC open failed: {type(e).__name__}: {e}") from None


BACKENDS = {SOFTWARE: PyAVBackend, HARDWARE: GStreamerNVENCBackend}


def register_backend(name, factory):
    """Hook for the hardware path of 3A: ``factory()`` returns an object with ``name``
    and ``open(path, width, height, rate)`` -> writer(write/close/abort)."""
    BACKENDS[name] = factory


def default_backends():
    """``ENCODER_BACKENDS`` in order of preference; ``libx264`` is always the last resort.
    ``auto`` tries ``nvv4l2h264enc`` first and falls back to ``libx264``."""
    raw = os.environ.get("ENCODER_BACKENDS", SOFTWARE)
    names = [HARDWARE, SOFTWARE] if raw.strip().lower() == "auto" else [
        n.strip() for n in raw.split(",") if n.strip()
    ]
    chain = []
    for name in names:
        if name in BACKENDS:
            chain.append(BACKENDS[name]())
        else:
            log.warning("unknown encoder backend %r ignored", name)
    if not any(getattr(b, "name", None) == SOFTWARE for b in chain):
        chain.append(BACKENDS[SOFTWARE]())
    return chain


# --- timeline ---------------------------------------------------------------------------------

def timeline(frames, fps=24.0, limit_t=None):
    """PTS (in TIME_BASE ticks) for every frame and the duration of the last one.

    Capture times give the PTS; if any is unknown (legacy recordings) the whole clip
    uses the declared ``fps``. PTS are forced strictly increasing (``adjusted`` counts
    corrections). The last frame lasts the typical interval, never past ``limit_t``."""
    fps = float(fps) if fps and fps > 0 else 24.0
    times = [f.t for f in frames]
    if not times:
        return [], 1, 0
    captured = all(t is not None for t in times)
    if not captured:
        times = [i / fps for i in range(len(frames))]
    t0 = times[0]
    pts, adjusted = [], 0
    for t in times:
        p = int(round((t - t0) / TIME_BASE))
        if pts and p <= pts[-1]:
            p = pts[-1] + 1
            adjusted += 1
        pts.append(p)
    recent = pts[-31:]
    steps = [b - a for a, b in zip(recent, recent[1:])]
    last = int(statistics.median(steps)) if steps else int(round(1 / fps / TIME_BASE))
    if limit_t is not None and captured:  # in ticks, so rounding never passes the limit
        last = min(last, int(round((limit_t - t0) / TIME_BASE)) - pts[-1])
    return pts, max(1, last), adjusted


# --- encoding ----------------------------------------------------------------------------------

def encode_clip(frames, out_path, *, fps=24.0, quality=0, limit_t=None, backends=None,
                max_bytes=None, stats=None) -> ClipResult:
    """Encode ``frames`` (list of :class:`ClipFrame`) into ``out_path`` and validate it.

    Tries each backend in order; a :class:`BackendError` (or invalid MP4 from a non-final
    backend) falls back to the next one. Raises :class:`EncodeError` if no valid clip
    can be produced."""
    out_path = Path(out_path)
    frames = list(frames)
    chain = list(backends) if backends is not None else default_backends()
    failed = []
    for idx, backend in enumerate(chain):
        has_fallback = idx < len(chain) - 1
        t0 = time.monotonic()
        try:
            result = _encode_with(backend, frames, out_path, fps, quality, limit_t, max_bytes,
                                  validate_as_backend_error=has_fallback)
        except BackendError as e:
            out_path.unlink(missing_ok=True)
            failed.append(backend.name)
            if stats is not None:
                stats["fallbacks"] = stats.get("fallbacks", 0) + 1
                reasons = stats.setdefault("fallback_reasons", {})
                reasons[backend.name] = reasons.get(backend.name, 0) + 1
            log.error("encoder backend %s failed after %.1fms (%s)%s", backend.name,
                      (time.monotonic() - t0) * 1000, str(e)[:200],
                      "" if not has_fallback else ", falling back")
            continue
        except BaseException:
            out_path.unlink(missing_ok=True)
            raise
        result.encode_ms = (time.monotonic() - t0) * 1000
        result.fallback_from = tuple(failed)
        if stats is not None:
            used = stats.setdefault("backends", {})
            used[result.backend] = used.get(result.backend, 0) + 1
        if failed:
            log.warning("clip encoded with %s in %.1fms after %s failed", result.backend,
                        result.encode_ms, ", ".join(failed))
        return result
    raise EncodeError(f"every encoder backend failed: {', '.join(failed) or 'none configured'}")


def _encode_with(backend, frames, out_path, fps, quality, limit_t, max_bytes, *,
                 validate_as_backend_error=False):
    pts, last_duration, adjusted = timeline(frames, fps, limit_t)
    rate = Fraction(float(fps) if fps and fps > 0 else 24.0).limit_denominator(1001)
    writer = None
    source = target = None
    pending = None  # (image, pts): one frame is held until the next one gives its duration
    written = corrupt = resized = 0
    try:
        for frame, p in zip(frames, pts):
            try:
                data = frame.load()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                image = None
            if image is None:
                corrupt += 1
                continue
            h, w = image.shape[:2]
            if writer is None:
                source = (w, h)
                target = even_size(w, h, 0.5 ** quality)
                writer = backend.open(out_path, target[0], target[1], rate)
            draw_boxes(image, frame.boxes)  # the decoded image is already an ephemeral copy
            if (w, h) != source:
                resized += 1
            if (w, h) != source or target != even_size(w, h):
                image = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
            else:
                image = image[:target[1], :target[0]]  # safe even trim for yuv420p
            if pending is not None:
                writer.write(np.ascontiguousarray(pending[0]), pending[1], p - pending[1])
                written += 1
                if max_bytes and out_path.exists() and out_path.stat().st_size > max_bytes:
                    raise EncodeError("clip over its size budget")
            pending = (image, p)
        if writer is None:
            raise EncodeError("no decodable frames")
        writer.write(np.ascontiguousarray(pending[0]), pending[1], last_duration)
        written += 1
        pending = None
        writer.close()
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    try:
        fsync(out_path)
        info = validate_mp4(out_path, expect_frames=written)
    except (EncodeError, OSError) as e:
        if validate_as_backend_error:
            raise BackendError(f"invalid output from {getattr(backend, 'name', '?')}: {e}") from None
        raise
    if max_bytes and info["size"] > max_bytes:
        raise EncodeError("clip over its size budget")
    return ClipResult(out_path, info["size"], info["sha256"], written, info["width"], info["height"],
                      info["duration"], getattr(backend, "name", "?"), corrupt=corrupt,
                      resized=resized, pts_adjusted=adjusted)


def fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# --- validation ------------------------------------------------------------------------------

def mp4_boxes(path):
    """Top-level MP4 boxes as (type, offset, size), verifying strict box boundaries (P2-A02)."""
    boxes = []
    size_total = os.path.getsize(path)
    with open(path, "rb") as f:
        offset = 0
        while offset < size_total:
            if offset + 8 > size_total:
                raise EncodeError("truncated MP4 box header")
            f.seek(offset)
            head = f.read(16)
            size, kind = int.from_bytes(head[:4], "big"), head[4:8].decode("latin-1")
            if size == 1:
                if len(head) < 16:
                    raise EncodeError("truncated 64-bit MP4 box header")
                size = int.from_bytes(head[8:16], "big")
                if size < 16:
                    raise EncodeError("malformed 64-bit MP4 box")
            elif size == 0:
                size = size_total - offset
            if size < 8:
                raise EncodeError("malformed MP4 box")
            if offset + size > size_total:
                raise EncodeError(f"truncated MP4 box {kind!r} (extends past EOF)")
            boxes.append((kind, offset, size))
            offset += size
    return boxes


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_mp4(path, expect_frames=None) -> dict:
    """A clip that may be published: H.264 4:2:0, even size, metadata before media,
    valid box boundaries, full decode of every frame, monotonic PTS and positive duration."""
    path = Path(path)
    size = path.stat().st_size if path.exists() else 0
    if size <= 0:
        raise EncodeError("empty MP4")
    kinds = [k for k, _, _ in mp4_boxes(path)]
    if not kinds or kinds[0] != "ftyp" or "moov" not in kinds or "mdat" not in kinds:
        raise EncodeError("invalid MP4 structure")
    if kinds.index("moov") > kinds.index("mdat"):
        raise EncodeError("moov after mdat: not progressive")
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise EncodeError("no video stream")
            stream = container.streams.video[0]
            ctx = stream.codec_context
            codec, pix_fmt, width, height = ctx.name, ctx.pix_fmt, ctx.width, ctx.height
            header_frames = stream.frames
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            decoded = 0
            prev_pts = None
            for frame in container.decode(video=0):
                if frame.pts is not None:
                    if prev_pts is not None and frame.pts <= prev_pts:
                        raise EncodeError(f"non-monotonic MP4 PTS ({frame.pts} <= {prev_pts})")
                    prev_pts = frame.pts
                decoded += 1
            if decoded == 0:
                raise EncodeError("no decodable frame")
    except EncodeError:
        raise
    except av.error.FFmpegError as e:
        raise EncodeError(f"unreadable MP4: {type(e).__name__}") from None
    if codec != "h264" or pix_fmt != "yuv420p" or width % 2 or height % 2:
        raise EncodeError(f"unexpected format {codec}/{pix_fmt} {width}x{height}")
    if duration <= 0.0:
        raise EncodeError(f"invalid MP4 duration {duration}")
    if header_frames and decoded != header_frames:
        raise EncodeError(f"truncated MP4: decoded {decoded} of {header_frames} declared frames")
    if expect_frames is not None and decoded != expect_frames:
        raise EncodeError(f"{decoded} frames decoded in the MP4, {expect_frames} written")
    return dict(size=size, sha256=sha256_file(path), frames=decoded, width=width, height=height,
                duration=duration, pix_fmt=pix_fmt, codec=codec)


# --- bounded consumer ------------------------------------------------------------------------

class Encoder:
    """One encoding consumer with explicit admission by jobs and by bytes.

    ``max_jobs`` counts queued plus running jobs; ``max_bytes`` their input bytes. A
    single job larger than ``max_bytes`` is still admitted when nothing else is
    queued or running, so no recording can starve. A failing job is logged and
    counted: the consumer never dies."""

    def __init__(self, max_jobs=MAX_ENCODE_JOBS, max_bytes=MAX_ENCODE_BYTES, *, name="encoder"):
        if max_jobs < 1 or max_bytes < 1:
            raise ValueError("encoder budget too small")
        self.max_jobs = int(max_jobs)
        self.max_bytes = int(max_bytes)
        self.name = name
        self._cv = threading.Condition()
        self._queue = deque()     # (fn, nbytes, on_drop)
        self._running = 0
        self._bytes = 0           # queued + running input bytes
        self._closed = False
        self._thread = None
        self.stats = dict(admitted=0, refused=0, done=0, failed=0, dropped=0, peak_jobs=0, peak_bytes=0)

    def _admits(self, nbytes):
        jobs = len(self._queue) + self._running
        if jobs >= self.max_jobs:
            return False
        return jobs == 0 or self._bytes + nbytes <= self.max_bytes

    def admits(self, nbytes) -> bool:
        with self._cv:
            return not self._closed and self._admits(int(nbytes))

    @property
    def closed(self) -> bool:
        with self._cv:
            return self._closed

    def wait_capacity(self, nbytes=0, timeout=None) -> bool:
        """Block until a job of ``nbytes`` would be admitted (or the consumer closes,
        or ``timeout``). The dispatcher sleeps here instead of polling a full encoder."""
        with self._cv:
            return self._cv.wait_for(lambda: self._closed or self._admits(int(nbytes)), timeout)

    def submit(self, fn, nbytes, on_drop=None) -> bool:
        """Queue ``fn()``; False (and nothing queued) when the budget is exhausted."""
        nbytes = int(nbytes)
        with self._cv:
            if self._closed or not self._admits(nbytes):
                self.stats["refused"] += 1
                return False
            self._queue.append((fn, nbytes, on_drop))
            self._bytes += nbytes
            self.stats["admitted"] += 1
            self.stats["peak_jobs"] = max(self.stats["peak_jobs"], len(self._queue) + self._running)
            self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self._bytes)
            self._cv.notify_all()
            return True

    def start(self):
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()

    def _loop(self):
        while self.run_one(block=True):
            pass

    def run_one(self, block=False) -> bool:
        """Run the oldest queued job on this thread. False when none (or closed)."""
        with self._cv:
            while not self._queue:
                if self._closed or not block:
                    return False
                self._cv.wait()
            fn, nbytes, _ = self._queue.popleft()
            self._running += 1
        try:
            fn()
            ok = True
        except Exception:
            ok = False
            log.exception("%s: job failed", self.name)
        finally:
            with self._cv:
                self._running -= 1
                self._bytes -= nbytes
                self.stats["done" if ok else "failed"] += 1
                self._cv.notify_all()
        return True

    def stop(self, timeout=10.0) -> bool:
        """Refuse new jobs, hand queued ones back (``on_drop``) and give the running
        one up to ``timeout`` to finish."""
        with self._cv:
            self._closed = True
            dropped = list(self._queue)
            self._queue.clear()
            for _, nbytes, _ in dropped:
                self._bytes -= nbytes
            self.stats["dropped"] += len(dropped)
            self._cv.notify_all()
        for _, _, on_drop in dropped:
            if on_drop is not None:
                try:
                    on_drop()
                except Exception:
                    log.exception("%s: returning a queued job failed", self.name)
        if self._thread is not None:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def metrics(self) -> dict:
        with self._cv:
            return dict(queued_jobs=len(self._queue), running_jobs=self._running, bytes=self._bytes,
                        max_jobs=self.max_jobs, max_bytes=self.max_bytes, **self.stats)
