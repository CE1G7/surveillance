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
BOX_COLOR = (255, 0, 0)  # blue in BGR, as the previous clips
BOX_THICKNESS = 2
SOFTWARE = "libx264"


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


BACKENDS = {SOFTWARE: PyAVBackend}


def register_backend(name, factory):
    """Hook for the hardware path of 3A: ``factory()`` returns an object with ``name``
    and ``open(path, width, height, rate)`` -> writer(write/close/abort)."""
    BACKENDS[name] = factory


def default_backends():
    """``ENCODER_BACKENDS`` in order of preference; ``libx264`` is always the last resort."""
    names = [n.strip() for n in os.environ.get("ENCODER_BACKENDS", SOFTWARE).split(",") if n.strip()]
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

    Tries each backend in order; a :class:`BackendError` falls back to the next one.
    Raises :class:`EncodeError` if no valid clip can be produced."""
    out_path = Path(out_path)
    frames = list(frames)
    chain = list(backends) if backends is not None else default_backends()
    failed = []
    for backend in chain:
        try:
            result = _encode_with(backend, frames, out_path, fps, quality, limit_t, max_bytes)
        except BackendError as e:
            out_path.unlink(missing_ok=True)
            failed.append(backend.name)
            if stats is not None:
                stats["fallbacks"] = stats.get("fallbacks", 0) + 1
            log.error("encoder backend %s failed (%s)%s", backend.name, str(e)[:200],
                      "" if backend is chain[-1] else ", falling back")
            continue
        except BaseException:
            out_path.unlink(missing_ok=True)
            raise
        result.fallback_from = tuple(failed)
        if failed:
            log.warning("clip encoded with %s after %s failed", result.backend, ", ".join(failed))
        return result
    raise EncodeError(f"every encoder backend failed: {', '.join(failed) or 'none configured'}")


def _encode_with(backend, frames, out_path, fps, quality, limit_t, max_bytes):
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
    fsync(out_path)
    info = validate_mp4(out_path, expect_frames=written)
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
    """Top-level MP4 boxes as (type, offset, size), read from their headers only."""
    boxes = []
    size_total = os.path.getsize(path)
    with open(path, "rb") as f:
        offset = 0
        while offset + 8 <= size_total:
            f.seek(offset)
            head = f.read(16)
            size, kind = int.from_bytes(head[:4], "big"), head[4:8].decode("latin-1")
            if size == 1:
                size = int.from_bytes(head[8:16], "big")
            elif size == 0:
                size = size_total - offset
            if size < 8:
                raise EncodeError("malformed MP4 box")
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
    and a first frame that decodes. Raises EncodeError otherwise."""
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
            frames = stream.frames
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if next(container.decode(video=0), None) is None:
                raise EncodeError("no decodable frame")
    except av.error.FFmpegError as e:
        raise EncodeError(f"unreadable MP4: {type(e).__name__}") from None
    if codec != "h264" or pix_fmt != "yuv420p" or width % 2 or height % 2:
        raise EncodeError(f"unexpected format {codec}/{pix_fmt} {width}x{height}")
    if expect_frames is not None and frames and frames != expect_frames:
        raise EncodeError(f"{frames} frames in the MP4, {expect_frames} written")
    return dict(size=size, sha256=sha256_file(path), frames=frames, width=width, height=height,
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
