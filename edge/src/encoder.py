"""MP4 clip encoding with Jetson NVENC (GStreamer remux) and PyAV libx264 fallback."""
import logging
import os
import queue
import statistics
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

log = logging.getLogger(__name__)

TIME_BASE = Fraction(1, 90000)
MAX_ENCODE_JOBS = int(os.environ.get("MAX_ENCODE_JOBS", "4"))
ENCODE_PRESET = os.environ.get("ENCODE_PRESET", "veryfast")
ENCODE_CRF = os.environ.get("ENCODE_CRF", "23")
ENCODE_THREADS = os.environ.get("ENCODE_THREADS", "2")
ENCODER_HW_BITRATE = int(os.environ.get("ENCODER_HW_BITRATE", "4000000"))
ENCODER_HW_IFRAMEINTERVAL = int(os.environ.get("ENCODER_HW_IFRAMEINTERVAL", "30"))
ENCODER_HW_TIMEOUT_S = float(os.environ.get("ENCODER_HW_TIMEOUT_S", "10.0"))
SOFTWARE, HARDWARE, MIN_HW_DIM = "libx264", "nvv4l2h264enc", 48


class EncodeError(Exception):
    pass


class BackendError(EncodeError):
    pass


@dataclass(frozen=True)
class ClipFrame:
    source: object               # Path or JPEG bytes
    t: float | None = None       # monotonic capture time (s)
    boxes: tuple | None = None   # ((x1, y1, x2, y2), ...) or None

    def load(self) -> bytes:
        return bytes(self.source) if isinstance(self.source, (bytes, bytearray, memoryview)) else Path(self.source).read_bytes()


@dataclass
class ClipResult:
    path: Path
    size: int
    frames: int
    width: int
    height: int
    duration: float
    backend: str
    fallback_from: tuple = ()
    corrupt: int = 0
    encode_ms: float = 0.0


def draw_boxes(image, boxes, color=(255, 0, 0), thickness=2):
    for b in boxes or ():
        x1, y1, x2, y2 = (int(round(float(v))) for v in b[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=thickness)
    return image


def even_size(width, height, scale=1.0) -> tuple[int, int]:
    w, h = max(2, int(width * scale)), max(2, int(height * scale))
    return w - w % 2, h - h % 2


def timeline(frames, fps=24.0, limit_t=None):
    """Capture times -> strictly increasing 1/90000 PTS ticks and last frame duration."""
    fps = float(fps) if fps and fps > 0 else 24.0
    times = [f.t for f in frames]
    if not times:
        return [], 1, 0
    captured = all(t is not None for t in times)
    if not captured:
        times = [i / fps for i in range(len(frames))]
    t0, pts, adjusted = times[0], [], 0
    for t in times:
        p = int(round((t - t0) / TIME_BASE))
        if pts and p <= pts[-1]:
            p, adjusted = pts[-1] + 1, adjusted + 1
        pts.append(p)
    recent = pts[-31:]
    steps = [b - a for a, b in zip(recent, recent[1:])]
    last = int(statistics.median(steps)) if steps else int(round(1 / fps / TIME_BASE))
    if limit_t is not None and captured:
        last = min(last, int(round((limit_t - t0) / TIME_BASE)) - pts[-1])
    return pts, max(1, last), adjusted


# --- Software backend (PyAV libx264) ------------------------------------------

class _PyAVWriter:
    def __init__(self, path: Path, codec: str, width: int, height: int, rate: Fraction, options: dict):
        self.container, self._durations = None, {}
        try:
            self.container = av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"})
            self.stream = self.container.add_stream(codec, rate=rate, options=options)
            self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
            self.stream.codec_context.time_base = TIME_BASE
        except (av.error.FFmpegError, ValueError, TypeError) as e:
            self.abort()
            raise BackendError(f"{codec} unavailable: {e}") from None

    def _mux(self, packets):
        for pkt in packets:
            if dur := self._durations.pop(pkt.pts, None):
                pkt.duration = dur
            self.container.mux(pkt)

    def write(self, bgr, pts: int, duration: int):
        try:
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts, frame.time_base, self._durations[pts] = pts, TIME_BASE, duration
            self._mux(self.stream.encode(frame))
        except (av.error.FFmpegError, ValueError) as e:
            raise BackendError(f"libx264 write failed: {e}") from None

    def close(self):
        try:
            self._mux(self.stream.encode())
            self.container.close()
            self.container = None
        except (av.error.FFmpegError, ValueError) as e:
            raise BackendError(f"libx264 finalize failed: {e}") from None

    def abort(self):
        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
            self.container = None


class PyAVBackend:
    def __init__(self, name=SOFTWARE, codec=SOFTWARE, options=None):
        self.name, self.codec = name, codec
        self.options = dict(options if options is not None else
                            {"preset": ENCODE_PRESET, "crf": ENCODE_CRF, "threads": ENCODE_THREADS, "bf": "0"})

    def open(self, path, width, height, rate):
        return _PyAVWriter(Path(path), self.codec, width, height, rate, self.options)


# --- Hardware backend (Jetson GStreamer NVENC -> Annex-B -> PyAV remux) -------

_GST_LOCK, _GST_MOD = threading.Lock(), None


def _load_gst():
    global _GST_MOD
    if _GST_MOD is None:
        with _GST_LOCK:
            if _GST_MOD is None:
                try:
                    import gi
                    gi.require_version("Gst", "1.0")
                    from gi.repository import Gst
                    Gst.init(None)
                    _GST_MOD = Gst
                except Exception as e:
                    raise BackendError(f"GStreamer unavailable: {e}") from None
    return _GST_MOD


def _remux_annexb_to_mp4(h264_path: Path, out_path: Path, timeline_ticks: list[tuple[int, int]]):
    if not h264_path.exists() or h264_path.stat().st_size == 0:
        raise BackendError("NVENC produced no H.264 bitstream")
    try:
        with av.open(str(h264_path), mode="r", format="h264") as inp:
            if not inp.streams.video:
                raise BackendError("NVENC bitstream has no video stream")
            in_stream = inp.streams.video[0]
            with av.open(str(out_path), mode="w", format="mp4", options={"movflags": "+faststart"}) as out:
                out_stream = out.add_stream_from_template(in_stream)
                out_stream.time_base = TIME_BASE
                muxed = 0
                for pkt in inp.demux(in_stream):
                    if pkt.size <= 0:
                        continue
                    if muxed >= len(timeline_ticks):
                        raise BackendError("NVENC produced more packets than frames")
                    pts, dur = timeline_ticks[muxed]
                    pkt.stream, pkt.pts, pkt.dts, pkt.duration, pkt.time_base = out_stream, pts, pts, dur, TIME_BASE
                    out.mux(pkt)
                    muxed += 1
        if muxed != len(timeline_ticks):
            raise BackendError(f"NVENC produced {muxed} packets for {len(timeline_ticks)} frames")
    except BackendError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as e:
        raise BackendError(f"NVENC remux failed: {e}") from None


class _GstNVENCWriter:
    def __init__(self, Gst, path: Path, width: int, height: int, *, bitrate: int, iframeinterval: int, timeout_s: float):
        self.Gst, self.path, self.width, self.height = Gst, Path(path), int(width), int(height)
        self.timeout_s = max(0.05, float(timeout_s))
        self._deadline = time.monotonic() + self.timeout_s
        self._h264_tmp = self.path.with_suffix(self.path.suffix + ".h264.tmp")
        self._h264_fh = self._pipe = self._src = self._sink = self._bus = None
        self._timeline: list[tuple[int, int]] = []
        try:
            self._build(bitrate, iframeinterval)
        except Exception as e:
            self.abort()
            raise e if isinstance(e, BackendError) else BackendError(f"NVENC init failed: {e}") from None

    def _check_bus(self, ctx: str):
        if (msg := self._bus.pop_filtered(self.Gst.MessageType.ERROR)) is not None:
            err, dbg = msg.parse_error()
            raise BackendError(f"GStreamer {ctx}: {err} ({dbg})")

    def _build(self, bitrate: int, iframeinterval: int):
        Gst = self.Gst
        if self.width < MIN_HW_DIM or self.height < MIN_HW_DIM:
            raise BackendError(f"frame {self.width}x{self.height} below NVENC minimum {MIN_HW_DIM}px")
        self._pipe = Gst.Pipeline.new(None)
        if self._pipe is None:
            raise BackendError("GStreamer Pipeline.new returned None")
        elems = [Gst.ElementFactory.make(f, n) for f, n in (
            ("appsrc", "src"), ("nvvidconv", "conv"), ("capsfilter", "nvmm_caps"),
            ("nvv4l2h264enc", "enc"), ("capsfilter", "h264_caps"), ("appsink", "sink"),
        )]
        if any(e is None for e in elems):
            raise BackendError("required GStreamer NVENC plugin missing")
        src, _, nvmm_caps, enc, h264_caps, sink = elems
        src.set_property("is-live", False)
        src.set_property("format", Gst.Format.TIME)
        src.set_property("block", True)
        src.set_property("caps", Gst.Caps.from_string(f"video/x-raw,format=BGRx,width={self.width},height={self.height},framerate=0/1"))
        nvmm_caps.set_property("caps", Gst.Caps.from_string(f"video/x-raw(memory:NVMM),format=NV12,width={self.width},height={self.height}"))
        for prop, val in (("bitrate", int(bitrate)), ("insert-sps-pps", True), ("copy-timestamp", True),
                          ("num-B-Frames", 0), ("iframeinterval", int(iframeinterval)), ("maxperf-enable", True)):
            if enc.find_property(prop) is not None:
                enc.set_property(prop, val)
        h264_caps.set_property("caps", Gst.Caps.from_string("video/x-h264,stream-format=byte-stream,alignment=au"))
        sink.set_property("sync", False)
        sink.set_property("max-buffers", 32)
        sink.set_property("drop", False)
        for el in elems:
            self._pipe.add(el)
        for a, b in zip(elems, elems[1:]):
            if not a.link(b):
                raise BackendError(f"GStreamer link failed: {a.get_name()} -> {b.get_name()}")
        self._h264_fh = self._h264_tmp.open("wb")
        self._src, self._sink, self._bus = src, sink, self._pipe.get_bus()
        if self._pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self._check_bus("start")
            raise BackendError("GStreamer NVENC failed to enter PLAYING")

    def _drain_sink(self, wait_ns: int = 0) -> bool:
        pulled = False
        while True:
            if time.monotonic() >= self._deadline:
                raise BackendError(f"NVENC timed out after {self.timeout_s:.1f}s")
            sample = self._sink.emit("try-pull-sample", wait_ns)
            if sample is None:
                return pulled
            pulled = True
            buf = sample.get_buffer()
            ok, info = buf.map(self.Gst.MapFlags.READ)
            if not ok:
                raise BackendError("failed to map NVENC buffer")
            try:
                self._h264_fh.write(info.data)
            finally:
                buf.unmap(info)
            if wait_ns:
                return True

    def write(self, bgr, pts: int, duration: int):
        raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA).tobytes()
        buf = self.Gst.Buffer.new_allocate(None, len(raw), None)
        buf.fill(0, raw)
        buf.pts = int(round(pts * 1_000_000_000 / 90000))
        buf.duration = max(1, int(round(duration * 1_000_000_000 / 90000)))
        if self._src.emit("push-buffer", buf) != self.Gst.FlowReturn.OK:
            self._check_bus("push-buffer")
            raise BackendError("appsrc push-buffer failed")
        self._timeline.append((int(pts), int(duration)))
        self._drain_sink(0)
        self._check_bus("write")

    def close(self):
        try:
            if self._src.emit("end-of-stream") != self.Gst.FlowReturn.OK:
                raise BackendError("appsrc end-of-stream failed")
            while True:
                if time.monotonic() >= self._deadline:
                    raise BackendError(f"NVENC EOS timed out after {self.timeout_s:.1f}s")
                if self._drain_sink(5_000_000):
                    continue
                self._check_bus("eos")
                if self._sink.get_property("eos"):
                    break
                if self._bus.pop_filtered(self.Gst.MessageType.EOS) is not None:
                    self._drain_sink(0)
                    break
        finally:
            self._teardown()
        try:
            _remux_annexb_to_mp4(self._h264_tmp, self.path, self._timeline)
        finally:
            self._h264_tmp.unlink(missing_ok=True)

    def _teardown(self):
        pipe, self._pipe = self._pipe, None
        if pipe is not None:
            try:
                pipe.set_state(self.Gst.State.NULL)
            except Exception:
                pass
        if self._h264_fh is not None:
            try:
                self._h264_fh.flush()
                self._h264_fh.close()
            finally:
                self._h264_fh = None

    def abort(self):
        self._teardown()
        self._h264_tmp.unlink(missing_ok=True)


class GStreamerNVENCBackend:
    """Jetson NVENC H.264 encoder (remux route only, 0 lost frames on JetPack 6)."""

    def __init__(self, name=HARDWARE, *, bitrate=ENCODER_HW_BITRATE, iframeinterval=ENCODER_HW_IFRAMEINTERVAL,
                 timeout_s=ENCODER_HW_TIMEOUT_S, gst_loader=_load_gst, writer_factory=_GstNVENCWriter):
        self.name, self.bitrate, self.iframeinterval, self.timeout_s = name, int(bitrate), int(iframeinterval), float(timeout_s)
        self._gst_loader, self._writer_factory = gst_loader, writer_factory

    def open(self, path, width, height, rate):
        Gst = self._gst_loader()
        for req in ("appsrc", "nvvidconv", "nvv4l2h264enc", "appsink"):
            if Gst.ElementFactory.find(req) is None:
                raise BackendError(f"GStreamer plugin {req!r} missing")
        return self._writer_factory(Gst, Path(path), width, height, bitrate=self.bitrate,
                                    iframeinterval=self.iframeinterval, timeout_s=self.timeout_s)


BACKENDS = {SOFTWARE: PyAVBackend, HARDWARE: GStreamerNVENCBackend}


def default_backends() -> list:
    raw = os.environ.get("ENCODER_BACKENDS", SOFTWARE).strip()
    names = [HARDWARE, SOFTWARE] if raw.lower() == "auto" else [n.strip() for n in raw.split(",") if n.strip()]
    chain = [BACKENDS[n]() for n in names if n in BACKENDS]
    if not any(getattr(b, "name", None) == SOFTWARE for b in chain):
        chain.append(PyAVBackend())
    return chain


# --- Clip encoding & consumer -------------------------------------------------

def _verify_mp4(path: Path) -> tuple[int, int, int, float]:
    size = path.stat().st_size if path.exists() else 0
    if size <= 0:
        raise EncodeError("empty MP4")
    try:
        with av.open(str(path)) as c:
            if not c.streams.video or next(c.decode(video=0), None) is None:
                raise EncodeError("MP4 has no decodable video frame")
            s = c.streams.video[0]
            return size, s.codec_context.width, s.codec_context.height, float(s.duration * s.time_base) if s.duration else 0.0
    except EncodeError:
        raise
    except av.error.FFmpegError as e:
        raise EncodeError(f"unreadable MP4: {e}") from None


def encode_clip(frames, out_path, *, fps=24.0, quality=0, limit_t=None, backends=None, stats=None) -> ClipResult:
    out_path, frames = Path(out_path), list(frames)
    chain = list(backends) if backends is not None else default_backends()
    pts, last_dur, _ = timeline(frames, fps, limit_t)
    rate = Fraction(float(fps) if fps and fps > 0 else 24.0).limit_denominator(1001)
    failed = []
    for idx, backend in enumerate(chain):
        has_fallback, t0 = idx < len(chain) - 1, time.monotonic()
        writer = source = target = pending = None
        written = corrupt = 0
        try:
            for frame, p in zip(frames, pts):
                try:
                    img = cv2.imdecode(np.frombuffer(frame.load(), np.uint8), cv2.IMREAD_COLOR)
                except (OSError, cv2.error):
                    img = None
                if img is None:
                    corrupt += 1
                    continue
                h, w = img.shape[:2]
                if writer is None:
                    source, target = (w, h), even_size(w, h, 0.5 ** quality)
                    writer = backend.open(out_path, target[0], target[1], rate)
                draw_boxes(img, frame.boxes)
                img = cv2.resize(img, target, interpolation=cv2.INTER_AREA) if ((w, h) != source or target != even_size(w, h)) else img[:target[1], :target[0]]
                if pending is not None:
                    writer.write(np.ascontiguousarray(pending[0]), pending[1], p - pending[1])
                    written += 1
                pending = (img, p)
            if writer is None:
                raise EncodeError("no decodable frames")
            writer.write(np.ascontiguousarray(pending[0]), pending[1], last_dur)
            written += 1
            writer.close()
            try:
                size, width, height, dur = _verify_mp4(out_path)
            except (EncodeError, OSError) as e:
                raise BackendError(f"invalid output from {backend.name}: {e}") if has_fallback else e
            return ClipResult(out_path, size, written, width, height, dur, backend.name,
                              tuple(failed), corrupt, (time.monotonic() - t0) * 1000)
        except BackendError as e:
            if writer is not None:
                writer.abort()
            out_path.unlink(missing_ok=True)
            failed.append(backend.name)
            if stats is not None:
                stats["fallbacks"] = stats.get("fallbacks", 0) + 1
            log.warning("encoder %s failed (%s)%s", backend.name, str(e)[:200], ", falling back" if has_fallback else "")
        except BaseException:
            if writer is not None:
                writer.abort()
            out_path.unlink(missing_ok=True)
            raise
    raise EncodeError(f"every encoder backend failed: {', '.join(failed) or 'none configured'}")


class Encoder:
    """Single background consumer thread over a bounded queue."""

    def __init__(self, max_jobs: int = MAX_ENCODE_JOBS, *, name: str = "encoder"):
        self.max_jobs, self.name = max(1, int(max_jobs)), name
        self._queue: queue.Queue = queue.Queue(maxsize=self.max_jobs)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = dict(submitted=0, dropped=0, done=0, failed=0)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()

    def submit(self, fn) -> bool:
        if self._stop.is_set():
            self.stats["dropped"] += 1
            return False
        try:
            self._queue.put_nowait(fn)
            self.stats["submitted"] += 1
            return True
        except queue.Full:
            self.stats["dropped"] += 1
            return False

    def run_one(self, block: bool = False, timeout: float = 0.2) -> bool:
        try:
            fn = self._queue.get(block=block, timeout=timeout if block else 0.0)
        except queue.Empty:
            return False
        try:
            fn()
            self.stats["done"] += 1
        except Exception:
            self.stats["failed"] += 1
            log.exception("%s: job failed", self.name)
        finally:
            self._queue.task_done()
        return True

    def _loop(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            if not self.run_one(block=True, timeout=0.1) and self._stop.is_set():
                return

    def stop(self, timeout: float = 10.0) -> bool:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(max(0.0, float(timeout)))
            return not self._thread.is_alive()
        return True
