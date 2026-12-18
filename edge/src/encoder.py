"""MP4 clip encoding with PyAV libx264 and a single bounded background worker."""
import logging
import os
import queue
import statistics
import threading
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

log = logging.getLogger(__name__)
TIME_BASE = Fraction(1, 90000)
MAX_ENCODE_JOBS = int(os.environ.get("MAX_ENCODE_JOBS", "4"))
ENCODE_PRESET = os.environ.get("ENCODE_PRESET", "superfast")
ENCODE_CRF = os.environ.get("ENCODE_CRF", "25")
ENCODE_THREADS = os.environ.get("ENCODE_THREADS", "4")
MAX_CLIP_FPS = 15.0


class EncodeError(Exception):
    pass


@dataclass(frozen=True)
class ClipFrame:
    source: object
    t: float | None = None
    boxes: tuple | None = None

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
    corrupt: int = 0
    encode_ms: float = 0.0


def draw_boxes(image, boxes, color=(255, 0, 0), thickness=2):
    for b in boxes or ():
        x1, y1, x2, y2 = (int(round(float(v))) for v in b[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=thickness)
    return image


def even_size(width, height) -> tuple[int, int]:
    w, h = max(2, int(width)), max(2, int(height))
    return w - w % 2, h - h % 2


def timeline(frames, fps=24.0, limit_t=None):
    """Capture times -> strictly increasing 1/90000 PTS ticks and last frame duration."""
    fps = float(fps) if fps and fps > 0 else 24.0
    times = [f.t for f in frames]
    if not times:
        return [], 1, 0
    captured = all(t is not None for t in times)
    times = times if captured else [i / fps for i in range(len(frames))]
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


def encode_clip(frames, out_path, *, fps=24.0, limit_t=None, max_fps=MAX_CLIP_FPS) -> ClipResult:
    out_path, frames = Path(out_path), list(frames)
    if max_fps and max_fps > 0 and len(frames) > 2:
        min_dt, kept, last_t = 1.0 / float(max_fps), [], -1e9
        for f in frames:
            if f.boxes or f.t is None or (f.t - last_t) >= min_dt - 1e-6:
                kept.append(f)
                if f.t is not None:
                    last_t = f.t
        frames = kept
    pts, last_dur, _ = timeline(frames, fps, limit_t)
    rate = Fraction(float(fps) if fps and fps > 0 else 24.0).limit_denominator(1001)
    opts = {"preset": ENCODE_PRESET, "crf": ENCODE_CRF, "threads": ENCODE_THREADS, "bf": "0"}
    t0, written, corrupt = time.monotonic(), 0, 0
    container = stream = source = target = first_pts = last_pts = None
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
            if container is None:
                source, target, first_pts = (w, h), even_size(w, h), p
                container = av.open(str(out_path), mode="w", format="mp4", options={"movflags": "+faststart"})
                stream = container.add_stream("libx264", rate=rate, options=opts)
                stream.width, stream.height, stream.pix_fmt, stream.codec_context.time_base = *target, "yuv420p", TIME_BASE
            draw_boxes(img, frame.boxes)
            img = cv2.resize(img, target, interpolation=cv2.INTER_AREA) if (w, h) != source else img[:target[1], :target[0]]
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
            vf.pts, vf.time_base = p, TIME_BASE
            for pkt in stream.encode(vf):
                container.mux(pkt)
            written, last_pts = written + 1, p
        if container is None:
            raise EncodeError("no decodable frames")
        for pkt in stream.encode():
            if pkt.pts == last_pts:
                pkt.duration = last_dur
            container.mux(pkt)
        container.close()
        container = None
        if not out_path.exists() or (size := out_path.stat().st_size) <= 0:
            raise EncodeError("empty MP4")
        return ClipResult(out_path, size, written, target[0], target[1],
                          float(((last_pts - first_pts) + last_dur) * TIME_BASE), corrupt, (time.monotonic() - t0) * 1000)
    except BaseException as e:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        out_path.unlink(missing_ok=True)
        if isinstance(e, (av.error.FFmpegError, ValueError, OSError)) and not isinstance(e, EncodeError):
            raise EncodeError(f"libx264 encode failed: {e}") from None
        raise


class Encoder:
    """Single background consumer thread over a bounded queue."""

    def __init__(self, max_jobs: int = MAX_ENCODE_JOBS, *, name: str = "encoder"):
        self.name, self._queue = name, queue.Queue(maxsize=max(1, int(max_jobs)))
        self._stop, self._thread, self.stats = threading.Event(), None, Counter()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()

    def submit(self, fn) -> bool:
        if not self._stop.is_set():
            try:
                self._queue.put_nowait(fn)
                return True
            except queue.Full:
                pass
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
