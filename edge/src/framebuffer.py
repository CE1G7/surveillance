"""Per-camera frame buffer: newest frame for inference and bounded JPEG ring for clips."""
import logging
import os
import queue
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from data import Frame, FrameMeta, JpegRef

log = logging.getLogger(__name__)
MIN_FPS, MAX_FPS = 1, 120
MAX_BUFFER_SECONDS = float(os.environ.get("MAX_BUFFER_SECONDS", "30"))
MAX_BUFFER_FRAMES = int(os.environ.get("MAX_BUFFER_FRAMES", "1800"))
MAX_BUFFER_BYTES = int(os.environ.get("MAX_BUFFER_BYTES", str(192 * 1024**2)))
JPEG_QUALITY = int(os.environ.get("BUFFER_JPEG_QUALITY", "90"))


class FrameBuffer:
    def __init__(self, fps=24.0, max_seconds=MAX_BUFFER_SECONDS, *, camera_id=0, max_frames=None,
                 max_bytes=None, quality=JPEG_QUALITY, monotonic=time.monotonic, clock=time.time):
        self.camera_id, self.fps, self.max_seconds = camera_id, float(fps), float(max_seconds)
        self.max_frames = MAX_BUFFER_FRAMES if max_frames is None else int(max_frames)
        self.max_bytes = MAX_BUFFER_BYTES if max_bytes is None else int(max_bytes)
        if self.max_seconds <= 0 or self.max_frames < 1 or self.max_bytes < 1:
            raise ValueError("frame buffer budget too small")
        self.quality, self.monotonic, self.clock = int(quality), monotonic, clock
        self.lock = threading.Lock()
        self._ready = threading.Condition(self.lock)
        self._latest, self.buffer = None, deque()
        self.ite, self.epoch, self.ring_bytes, self._size, self.last_frame_at, self.stats = -1, 0, 0, None, None, Counter()

    def new_epoch(self) -> int:
        with self.lock:
            self.epoch += 1
            self.stats["epochs"] += 1
            self._drop_latest()
            self._size = None
            return self.epoch

    def set_frame(self, frame_in: np.ndarray, fps=None, *, pts=None) -> FrameMeta:
        mono, utc = self.monotonic(), self.clock()
        h, w = frame_in.shape[:2]
        data = None
        try:
            ok, jpg = cv2.imencode(".jpg", frame_in, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            data = jpg.tobytes() if ok and jpg is not None and jpg.size else None
        except cv2.error as e:
            log.warning("camera %s: JPEG compression failed (%s)", self.camera_id, e)
        with self.lock:
            if fps and MIN_FPS <= fps <= MAX_FPS:
                self.fps = float(fps)
            if self._size is not None and self._size != (w, h):
                self.epoch += 1
                self.stats["dimension_changes"] += 1
            self._size, self.ite = (w, h), self.ite + 1
            meta = FrameMeta(self.camera_id, self.epoch, self.ite, mono, utc, w, h, pts)
            ref = JpegRef(meta, data) if data is not None else None
            self._drop_latest()
            self._latest = Frame(self.ite, frame_in, ts=utc, meta=meta, jpeg=ref)
            self.stats["frames"] += 1
            if ref is None:
                self.stats["jpeg_failures"] += 1
            else:
                self.buffer.append(ref)
                self.ring_bytes += ref.nbytes
            self.last_frame_at = mono
            while self.buffer and (len(self.buffer) > self.max_frames or self.ring_bytes > self.max_bytes
                                   or mono - self.buffer[0].meta.captured_mono > self.max_seconds):
                self.ring_bytes -= self.buffer.popleft().nbytes
                self.stats["evicted"] += 1
            self._ready.notify_all()
            return meta

    def _drop_latest(self) -> None:
        if self._latest is not None:
            self.stats["not_analysed"] += 1
            self._latest = None

    def get_frame(self, timeout: float) -> Frame:
        with self._ready:
            if not self._ready.wait_for(lambda: self._latest is not None, timeout):
                raise queue.Empty
            frame, self._latest = self._latest, None
            return frame

    def find(self, key) -> JpegRef | None:
        with self.lock:
            for ref in reversed(self.buffer):
                if ref.key == key:
                    return ref
                if ref.meta.frame_id < key[2]:
                    return None
            return None

    def window(self, epoch: int, start_mono: float, end_mono: float | None = None) -> tuple[list[JpegRef], bool]:
        with self.lock:
            refs, complete = [], False
            for ref in reversed(self.buffer):
                if ref.meta.stream_epoch != epoch:
                    if ref.meta.stream_epoch < epoch:
                        break
                    continue
                if end_mono is not None and ref.meta.captured_mono > end_mono:
                    continue
                if ref.meta.captured_mono < start_mono:
                    complete = True
                    break
                refs.append(ref)
            refs.reverse()
            return refs, complete
