"""Per-camera frame buffer: newest frame for inference and bounded JPEG ring for clips."""
import logging
import os
import queue
import threading
import time
import uuid
from collections import deque

import cv2
import numpy as np

from data import Frame, FrameMeta, JpegRef

log = logging.getLogger(__name__)

MIN_FPS, MAX_FPS = 1, 120
MAX_BUFFER_SECONDS = float(os.environ.get("MAX_BUFFER_SECONDS", "30"))
MAX_BUFFER_FRAMES = int(os.environ.get("MAX_BUFFER_FRAMES", "1800"))
MAX_BUFFER_BYTES = int(os.environ.get("MAX_BUFFER_BYTES", str(192 * 1024**2)))
JPEG_QUALITY = int(os.environ.get("BUFFER_JPEG_QUALITY", "90"))

PENDING, IN_FLIGHT, SKIPPED = "PENDING", "IN_FLIGHT", "SKIPPED"
UNRESOLVED = (PENDING, IN_FLIGHT)


class FrameBuffer:
    def __init__(self, fps=24.0, max_seconds=MAX_BUFFER_SECONDS, *, camera_id=0, max_frames=None,
                 max_bytes=None, quality=JPEG_QUALITY, monotonic=time.monotonic, clock=time.time):
        self.camera_id = camera_id
        self.capture_id = uuid.uuid4().hex
        self.fps = float(fps)
        self.max_seconds = float(max_seconds)
        self.max_frames = MAX_BUFFER_FRAMES if max_frames is None else int(max_frames)
        self.max_bytes = MAX_BUFFER_BYTES if max_bytes is None else int(max_bytes)
        if self.max_seconds <= 0 or self.max_frames < 1 or self.max_bytes < 1:
            raise ValueError("frame buffer budget too small")
        self.quality = int(quality)
        self.monotonic, self.clock = monotonic, clock
        self.lock = threading.Lock()
        self._ready = threading.Condition(self.lock)
        self._latest: Frame | None = None
        self.buffer: deque[JpegRef] = deque()
        self._analysis: dict = {}
        self.ite = -1
        self.epoch = 0
        self._size: tuple[int, int] | None = None
        self.last_frame_at: float | None = None
        self.ring_bytes = 0
        self.stats = dict(frames=0, evicted=0, evicted_bytes=0, not_analysed=0, analysed=0,
                          jpeg_failures=0, epochs=0, dimension_changes=0, stale_results=0)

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
            if ok and jpg is not None and jpg.size:
                data = jpg.tobytes()
        except cv2.error as e:
            log.warning("camera %s: JPEG compression failed (%s)", self.camera_id, e)
        with self.lock:
            if fps and MIN_FPS <= fps <= MAX_FPS:
                self.fps = float(fps)
            if self._size is not None and self._size != (w, h):
                self.epoch += 1
                self.stats["dimension_changes"] += 1
            self._size = (w, h)
            self.ite += 1
            meta = FrameMeta(self.camera_id, self.epoch, self.ite, mono, utc, w, h, pts, self.capture_id)
            ref = JpegRef(meta, data) if data is not None else None
            self._drop_latest()
            self._latest = Frame(self.ite, frame_in, ts=utc, meta=meta, jpeg=ref)
            self.stats["frames"] += 1
            if ref is None:
                self.stats["jpeg_failures"] += 1
            else:
                self.buffer.append(ref)
                self.ring_bytes += ref.nbytes
                self._analysis[meta.key] = PENDING
            self.last_frame_at = mono
            self._trim(mono)
            self._ready.notify_all()
            return meta

    def _drop_latest(self) -> None:
        if self._latest is not None:
            key = self._latest.meta.key
            if self._analysis.get(key) == PENDING:
                self._analysis[key] = SKIPPED
            self.stats["not_analysed"] += 1
            self._latest = None

    def _trim(self, now: float) -> None:
        while self.buffer and (len(self.buffer) > self.max_frames or self.ring_bytes > self.max_bytes
                               or now - self.buffer[0].meta.captured_mono > self.max_seconds):
            ref = self.buffer.popleft()
            self.ring_bytes -= ref.nbytes
            self.stats["evicted"] += 1
            self.stats["evicted_bytes"] += ref.nbytes
            self._analysis.pop(ref.key, None)

    def trim(self) -> None:
        with self.lock:
            self._trim(self.monotonic())

    def get_frame(self, timeout: float) -> Frame:
        with self._ready:
            if not self._ready.wait_for(lambda: self._latest is not None, timeout):
                raise queue.Empty
            frame, self._latest = self._latest, None
            if self._analysis.get(frame.meta.key) == PENDING:
                self._analysis[frame.meta.key] = IN_FLIGHT
            return frame

    def annotate(self, meta: FrameMeta, objs) -> bool:
        with self.lock:
            key = meta.key
            if (key[0] != self.camera_id or getattr(meta, "capture", None) != self.capture_id
                    or key not in self._analysis):
                self.stats["stale_results"] += 1
                return False
            self._analysis[key] = tuple(objs or ())
            self.stats["analysed"] += 1
            return True

    def analysis(self, ref: JpegRef):
        with self.lock:
            return self._analysis.get(ref.key)

    def refs_since(self, after_id: int) -> list[JpegRef]:
        with self.lock:
            out = []
            for ref in reversed(self.buffer):
                if ref.meta.frame_id <= after_id:
                    break
                out.append(ref)
            out.reverse()
            return out

    def find(self, key) -> JpegRef | None:
        with self.lock:
            for ref in reversed(self.buffer):
                if ref.key == key:
                    return ref
                if ref.meta.frame_id < key[2]:
                    return None
            return None

    def window(self, epoch: int, start_mono: float) -> tuple[list[JpegRef], bool]:
        with self.lock:
            refs, complete = [], False
            for ref in reversed(self.buffer):
                if ref.meta.stream_epoch != epoch:
                    if ref.meta.stream_epoch < epoch:
                        break
                    continue
                if ref.meta.captured_mono < start_mono:
                    complete = True
                    break
                refs.append(ref)
            refs.reverse()
            return refs, complete

    def metrics(self) -> dict:
        with self.lock:
            return dict(frames_in_ring=len(self.buffer), ring_bytes=self.ring_bytes,
                        tracked_results=len(self._analysis), epoch=self.epoch, **self.stats)
