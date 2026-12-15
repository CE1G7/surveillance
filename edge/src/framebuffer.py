"""Capture side of one camera: the newest frame for inference and a bounded ring of
immutable JPEG references for evidence.

``set_frame`` compresses outside the lock, then publishes image, metadata and JPEG
of the same capture together. The ring is trimmed by monotonic age, frame count and
bytes at once. Recordings *pin* the references they still need; a pinned frame that
leaves the ring stays in memory, counted once however many recordings hold it, until
the last one releases it. There is no inference here: boxes are only attached to the
capture whose ``(camera_id, stream_epoch, frame_id)`` they were computed on.
"""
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
MAX_BUFFER_FRAMES = int(os.environ.get("MAX_BUFFER_FRAMES", "1800"))            # 30 s at 60 fps
MAX_BUFFER_BYTES = int(os.environ.get("MAX_BUFFER_BYTES", str(192 * 1024**2)))  # per camera
JPEG_QUALITY = int(os.environ.get("BUFFER_JPEG_QUALITY", "90"))


class _State:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


PENDING = _State("PENDING")      # captured, waiting in the newest-frame slot
IN_FLIGHT = _State("IN_FLIGHT")  # taken by the inference loop, result not reported yet
SKIPPED = _State("SKIPPED")      # replaced in the slot before inference took it: never analysed
UNRESOLVED = (PENDING, IN_FLIGHT)


class FrameBuffer:
    def __init__(self, fps=24.0, max_seconds=MAX_BUFFER_SECONDS, *, camera_id=0, max_frames=None,
                 max_bytes=None, quality=JPEG_QUALITY, monotonic=time.monotonic, clock=time.time):
        self.camera_id = camera_id
        self.capture_id = uuid.uuid4().hex  # never reused: identifies this capture session
        self.fps = float(fps)
        self.max_seconds = float(max_seconds)
        self.max_frames = MAX_BUFFER_FRAMES if max_frames is None else int(max_frames)
        self.max_bytes = MAX_BUFFER_BYTES if max_bytes is None else int(max_bytes)
        if self.max_seconds <= 0 or self.max_frames < 1 or self.max_bytes < 1:
            raise ValueError("frame buffer budget too small")
        self.quality = int(quality)
        self.monotonic = monotonic
        self.clock = clock
        self.lock = threading.Lock()
        self._ready = threading.Condition(self.lock)
        self._frame_listeners = []   # optional lightweight callbacks notified outside self.lock
        self._latest = None          # newest Frame not yet taken by inference
        self.buffer = deque()        # JpegRef, oldest first
        self._analysis = {}          # key -> PENDING | IN_FLIGHT | SKIPPED | tuple(Obj)
        self._pins = {}              # JpegRef -> number of holders outside the ring
        self.ite = -1                # id of the newest frame (monotonic across epochs)
        self.epoch = 0
        self._size = None
        self.last_frame_at = None    # time.monotonic() of the newest frame
        self.ring_bytes = 0
        self.pinned_bytes = 0        # pinned references, each counted once
        self.outside_bytes = 0       # pinned references already evicted from the ring
        self.stats = dict(frames=0, evicted=0, evicted_bytes=0, not_analysed=0, analysed=0,
                          jpeg_failures=0, epochs=0, dimension_changes=0, stale_results=0)

    # --- capture -----------------------------------------------------------------

    def new_epoch(self):
        """A new connection of the source: windows of the previous one must close."""
        with self.lock:
            self.epoch += 1
            self.stats["epochs"] += 1
            self._drop_latest()
            self._size = None
            return self.epoch

    def set_frame(self, frame_in: np.ndarray, fps=None, *, pts=None, expected_epoch: int | None = None) -> FrameMeta | None:
        """Publish the newest capture. Returns its metadata, or None if ``expected_epoch``
        was invalidated (e.g. stale/disconnect epoch bump) while compressing JPEG (P1-A04)."""
        mono, utc = self.monotonic(), self.clock()
        h, w = frame_in.shape[:2]
        data = None
        try:  # compression outside the lock, and its result always checked
            ok, jpg = cv2.imencode(".jpg", frame_in, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok and jpg is not None and jpg.size:
                data = jpg.tobytes()
        except cv2.error as e:
            log.warning("camera %s: JPEG compression failed (%s)", self.camera_id, e)
        with self.lock:
            if expected_epoch is not None and self.epoch != expected_epoch:
                self.stats["stale_results"] += 1
                return None
            if fps and MIN_FPS <= fps <= MAX_FPS:
                self.fps = float(fps)
            if self._size is not None and self._size != (w, h):
                # New geometry, new stream: recordings of the previous one close.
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
                self.stats["jpeg_failures"] += 1  # a counted hole in the evidence
            else:
                self.buffer.append(ref)
                self.ring_bytes += ref.nbytes
                self._analysis[meta.key] = PENDING
            self.last_frame_at = mono
            self._trim(mono)
            self._ready.notify_all()
            listeners = tuple(self._frame_listeners) if self._frame_listeners else ()
        for cb in listeners:
            try:
                cb()
            except Exception:
                log.exception("camera %s: frame listener failed", self.camera_id)
        return meta

    def add_frame_listener(self, cb) -> None:
        """Register a callback invoked (outside ``self.lock``) whenever a new frame is stored."""
        with self.lock:
            if cb not in self._frame_listeners:
                self._frame_listeners.append(cb)

    def remove_frame_listener(self, cb) -> None:
        with self.lock:
            try:
                self._frame_listeners.remove(cb)
            except ValueError:
                pass

    def _drop_latest(self):
        if self._latest is not None:
            key = self._latest.meta.key
            if self._analysis.get(key) is PENDING:
                self._analysis[key] = SKIPPED
            self.stats["not_analysed"] += 1
            self._latest = None

    def _trim(self, now):
        ring = self.buffer
        while ring and (len(ring) > self.max_frames or self.ring_bytes > self.max_bytes
                        or now - ring[0].meta.captured_mono > self.max_seconds):
            ref = ring.popleft()
            self.ring_bytes -= ref.nbytes
            self.stats["evicted"] += 1
            self.stats["evicted_bytes"] += ref.nbytes
            if ref in self._pins:
                self.outside_bytes += ref.nbytes
            else:
                self._analysis.pop(ref.key, None)

    def trim(self):
        """Apply the age limit even when no frame arrives (stream cut)."""
        with self.lock:
            self._trim(self.monotonic())

    # --- inference side -------------------------------------------------------------

    def get_frame(self, timeout):
        """The newest frame (image, metadata and JPEG of the same capture)."""
        with self._ready:
            if not self._ready.wait_for(lambda: self._latest is not None, timeout):
                raise queue.Empty
            frame, self._latest = self._latest, None
            if self._analysis.get(frame.meta.key) is PENDING:
                self._analysis[frame.meta.key] = IN_FLIGHT
            return frame

    def annotate(self, meta: FrameMeta, objs) -> bool:
        """Record the inference result of exactly this capture (empty = analysed, no person)."""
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
        """``tuple`` of boxes, PENDING/IN_FLIGHT (still possible), SKIPPED, or None (unknown)."""
        with self.lock:
            return self._analysis.get(ref.key)

    # --- recordings ---------------------------------------------------------------------

    def refs_since(self, after_id: int) -> list[JpegRef]:
        """References still in the ring with ``frame_id > after_id``, oldest first."""
        with self.lock:
            out = []
            for ref in reversed(self.buffer):
                if ref.meta.frame_id <= after_id:
                    break
                out.append(ref)
            out.reverse()
            return out

    def find(self, key):
        """The ring's reference for exactly ``key``, or None once evicted."""
        with self.lock:
            for ref in reversed(self.buffer):
                if ref.key == key:
                    return ref
                if ref.meta.frame_id < key[2]:
                    return None
            return None

    def window(self, epoch: int, start_mono: float):
        """Frames of ``epoch`` captured at or after ``start_mono``, and whether the ring
        still held the whole preroll (an older frame of the same epoch exists)."""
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

    def pin(self, refs):
        with self.lock:
            for ref in refs:
                n = self._pins.get(ref, 0)
                if n == 0:
                    self.pinned_bytes += ref.nbytes
                    if not self._in_ring(ref):
                        self.outside_bytes += ref.nbytes
                self._pins[ref] = n + 1

    def unpin(self, refs):
        with self.lock:
            for ref in refs:
                n = self._pins.get(ref, 0)
                if n <= 0:
                    raise ValueError("reference was not pinned")
                if n > 1:
                    self._pins[ref] = n - 1
                    continue
                del self._pins[ref]
                self.pinned_bytes -= ref.nbytes
                if not self._in_ring(ref):
                    self.outside_bytes -= ref.nbytes
                    self._analysis.pop(ref.key, None)

    def _in_ring(self, ref):
        return bool(self.buffer) and ref.meta.frame_id >= self.buffer[0].meta.frame_id

    def metrics(self) -> dict:
        """Exact memory accounting: ``resident_bytes`` is every JPEG byte this camera
        keeps alive (ring plus pinned references that already left it)."""
        with self.lock:
            return dict(frames_in_ring=len(self.buffer), ring_bytes=self.ring_bytes,
                        pinned_refs=len(self._pins), pinned_bytes=self.pinned_bytes,
                        pinned_outside_ring_bytes=self.outside_bytes,
                        resident_bytes=self.ring_bytes + self.outside_bytes,
                        tracked_results=len(self._analysis), epoch=self.epoch,
                        max_frames=self.max_frames, max_bytes=self.max_bytes,
                        max_seconds=self.max_seconds, **self.stats)
