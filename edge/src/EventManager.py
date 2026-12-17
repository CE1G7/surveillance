"""Turns confirmed episodes into immediate Phase A alerts and bounded MP4 clips."""
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial

import cv2
import numpy as np

from data import Frame, FrameMeta, JpegRef, Obj
from encoder import ClipFrame, Encoder, encode_clip
from eventbuffer import SNAPSHOT_LIMIT, EventBuffer

log = logging.getLogger(__name__)

PRE_EVENT_SECONDS = float(os.environ.get("PRE_EVENT_SECONDS", "3"))
MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", "15"))
POST_EMPTY_SECONDS = float(os.environ.get("POST_EMPTY_SECONDS", "3"))


@dataclass(eq=False)
class Session:
    uid: uuid.UUID
    camera_id: int
    framebuffer: object
    started_mono: float
    last_hit_mono: float
    fps: float = 24.0
    epoch: int | None = None
    size: tuple | None = None
    cursor: int = -1
    refs: list[JpegRef] = field(default_factory=list)
    boxes_by_key: dict = field(default_factory=dict)
    closed: bool = False
    sealed: bool = False
    rejected: bool = False


class EventManager:
    """Persists Phase A alerts immediately on disk, gathers bounded in-RAM ``JpegRef``
    windows (preroll + active episode), encodes MP4 clips and attaches them to ``EventBuffer``."""

    def __init__(self, buffer: EventBuffer, heartbeat, *, encoder=None, encode_queue: Encoder | None = None,
                 backends=None, pre_event_s: float = PRE_EVENT_SECONDS, max_clip_s: float = MAX_CLIP_SECONDS,
                 post_empty_s: float = POST_EMPTY_SECONDS, tick_s: float = 0.1,
                 clock=time.time, monotonic=time.monotonic):
        self.buffer, self.heartbeat = buffer, heartbeat
        self.stats = dict(alerts=0, lost_alerts=0, clips=0, encode_failures=0, fallbacks=0)
        self.encoder = encoder or partial(encode_clip, backends=backends, stats=self.stats)
        self.encode_queue = encode_queue or Encoder(name="event-encoder")
        self.pre_event_s, self.max_clip_s, self.post_empty_s = float(pre_event_s), float(max_clip_s), float(post_empty_s)
        self.tick_s, self.clock, self.monotonic = max(0.01, float(tick_s)), clock, monotonic
        self._cv = threading.Condition(threading.Lock())
        self._sessions: list[Session] = []
        self._stopping = threading.Event()
        self._window_thread: threading.Thread | None = None

    def start(self) -> None:
        self._stopping.clear()
        self.encode_queue.start()
        self._window_thread = threading.Thread(target=self._window_loop, name="event-windows", daemon=True)
        self._window_thread.start()

    def stop(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._stopping.set()
        with self._cv:
            for s in self._sessions:
                s.closed = True
            self._cv.notify_all()
        if self._window_thread is not None and self._window_thread.is_alive():
            self._window_thread.join(max(0.0, deadline - time.monotonic()))
        self.step_windows(force_seal=True)
        enc_ok = self.encode_queue.stop(max(0.0, deadline - time.monotonic()))
        return bool(enc_ok and (self._window_thread is None or not self._window_thread.is_alive()))

    def confirm(self, camera_id: int, framebuffer, detections: list[Frame], *,
                zone_id: str | None = None, config_version: int | None = None) -> Session:
        now = float(self.monotonic())
        session = Session(uuid.uuid4(), camera_id, framebuffer, now, now,
                          fps=float(getattr(framebuffer, "fps", 0) or 24.0))
        if self._stopping.is_set():
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        try:
            pairs = [(f, o) for f in detections for o in (f.objs or [])]
            if not pairs:
                raise ValueError("event has no detections")
            best_frame, best = max(pairs, key=lambda p: p[1].conf if p[1].conf is not None else -1)
            payload = {
                "camera_id": camera_id,
                "detected_at": (datetime.fromtimestamp(detections[0].ts, timezone.utc)
                                if detections[0].ts is not None else datetime.now(timezone.utc)).isoformat(),
                "confidence": min(1.0, max(0.0, float(best.conf if best.conf is not None else 0.0))),
                "bbox": normalised_bbox(best, frame_size(best_frame)),
                "zone_id": zone_id,
                "config_version": int(config_version if config_version is not None
                                      else getattr(self.heartbeat, "config_version", 0) or 0),
                "snapshot_base64": None,
            }
            snap = None
            try:
                ref = best_frame.jpeg or (framebuffer.find(best_frame.meta.key)
                                          if best_frame.meta is not None and hasattr(framebuffer, "find") else None)
                snap = snapshot_jpeg(best_frame, best, ref)
            except Exception as e:
                log.warning("event %s: snapshot failed (%s), sending alert without snapshot", session.uid, e)
            self.buffer.create_alert(session.uid, payload, snap)
            self.stats["alerts"] += 1
            self._init_window(session, framebuffer, detections, now)
        except Exception:
            log.exception("could not build the alert for camera %s", camera_id)
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        with self._cv:
            self._sessions.append(session)
            self._cv.notify_all()
        return session

    def extend(self, session: Session, frame: Frame) -> None:
        if session is None or session.rejected or session.sealed:
            return
        with self._cv:
            if session.sealed:
                return
            meta = getattr(frame, "meta", None)
            session.last_hit_mono = meta.captured_mono if meta is not None else float(self.monotonic())
            if meta is not None and frame.objs is not None:
                session.boxes_by_key[meta.key] = [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in frame.objs]
            if not hasattr(session.framebuffer, "refs_since"):
                ref = _frame_to_ref(session.camera_id, frame, session.last_hit_mono)
                if ref is not None:
                    session.refs.append(ref)
                    if frame.objs is not None:
                        session.boxes_by_key[ref.key] = [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in frame.objs]

    def finish(self, session: Session) -> None:
        if session is None or session.rejected:
            return
        with self._cv:
            session.closed = True
            self._cv.notify_all()

    def _init_window(self, session: Session, fb, detections: list[Frame], now: float) -> None:
        for f in detections:
            if f.meta is not None and f.objs is not None:
                session.boxes_by_key[f.meta.key] = [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in f.objs]
        metas = [f.meta for f in detections if f.meta is not None]
        if metas and hasattr(fb, "window"):
            session.epoch, session.size = metas[0].stream_epoch, metas[0].size
            session.started_mono, session.last_hit_mono = metas[0].captured_mono, metas[-1].captured_mono
            refs, _ = fb.window(session.epoch, session.started_mono - self.pre_event_s)
            refs = [r for r in refs if r.meta.size == session.size]
            if refs:
                session.started_mono, session.refs, session.cursor = refs[0].meta.captured_mono, list(refs), refs[-1].meta.frame_id
            else:
                session.cursor = metas[0].frame_id - 1
        else:
            for idx, f in enumerate(detections):
                t = f.meta.captured_mono if f.meta is not None else (now + idx / max(1.0, session.fps))
                ref = _frame_to_ref(session.camera_id, f, t)
                if ref is not None:
                    session.refs.append(ref)
                    if f.objs is not None:
                        session.boxes_by_key[ref.key] = [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in f.objs]

    def _collect_refs(self, session: Session) -> bool:
        fb = session.framebuffer
        if not hasattr(fb, "refs_since") or session.epoch is None:
            return False
        broke = False
        for ref in fb.refs_since(session.cursor):
            if ref.meta.stream_epoch != session.epoch or (session.size and ref.meta.size != session.size):
                broke = True
                break
            if session.refs and (ref.meta.captured_mono - session.started_mono) >= self.max_clip_s:
                broke = True
                break
            session.refs.append(ref)
            session.cursor = ref.meta.frame_id
        return broke or getattr(fb, "epoch", session.epoch) != session.epoch

    def step_windows(self, *, force_seal: bool = False) -> int:
        now = float(self.monotonic())
        to_encode, remaining = [], []
        with self._cv:
            for s in self._sessions:
                broke = self._collect_refs(s)
                span = (s.refs[-1].meta.captured_mono - s.started_mono) if s.refs else (now - s.started_mono)
                if force_seal or s.closed or broke or (now - s.last_hit_mono) >= self.post_empty_s or span >= self.max_clip_s or (now - s.started_mono) >= self.max_clip_s:
                    s.sealed = True
                    to_encode.append(s)
                else:
                    remaining.append(s)
            self._sessions = remaining
        for s in to_encode:
            self._submit_encode(s)
        return len(to_encode)

    def _window_loop(self) -> None:
        while not self._stopping.is_set():
            self.step_windows()
            with self._cv:
                self._cv.wait(timeout=self.tick_s)
        self.step_windows(force_seal=True)

    def _submit_encode(self, session: Session) -> None:
        analysis_fn = getattr(session.framebuffer, "analysis", None)
        frames = []
        for ref in session.refs:
            boxes = session.boxes_by_key.get(ref.key)
            if boxes is None and analysis_fn is not None:
                res = analysis_fn(ref)
                if isinstance(res, tuple):
                    boxes = [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in res]
            frames.append(ClipFrame(ref.data, ref.meta.captured_mono,
                                    None if boxes is None else tuple(tuple(b) for b in boxes)))
        if not frames:
            self.buffer.mark_clip_failed(session.uid, "no frames collected")
            return
        if not self.encode_queue.submit(partial(self._encode_job, session.uid, frames, session.fps, session.started_mono + self.max_clip_s)):
            self.stats["encode_failures"] += 1
            self.buffer.mark_clip_failed(session.uid, "encode queue full")

    def _encode_job(self, uid: uuid.UUID, frames: list[ClipFrame], fps: float, limit_t: float) -> None:
        tmp = self.buffer.dir / f".{uid}.clip.tmp.mp4"
        try:
            res = self.encoder(frames, tmp, fps=fps, limit_t=limit_t)
            if self.buffer.attach_clip(uid, tmp):
                self.stats["clips"] += 1
                log.info("event %s: clip ready (%s, %d frames, %d bytes, %.0f ms)", uid,
                         getattr(res, "backend", "?"), getattr(res, "frames", len(frames)),
                         getattr(res, "size", 0), getattr(res, "encode_ms", 0.0))
        except Exception as e:
            self.stats["encode_failures"] += 1
            log.error("event %s: clip encoding failed (%s)", uid, e)
            self.buffer.mark_clip_failed(uid, str(e))
        finally:
            tmp.unlink(missing_ok=True)


def _frame_to_ref(camera_id: int, frame: Frame, mono: float) -> JpegRef | None:
    if frame.jpeg is not None:
        return frame.jpeg
    if frame.image is None:
        return None
    ok, jpg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    h, w = frame.image.shape[:2]
    meta = frame.meta or FrameMeta(camera_id, 0, frame.id, mono, frame.ts or time.time(), w, h)
    return JpegRef(meta, jpg.tobytes())


def snapshot_jpeg(frame: Frame, obj: Obj, ref: JpegRef | None = None) -> bytes:
    if frame.image is not None:
        image = frame.image.copy()
    else:
        ref = ref if ref is not None else frame.jpeg
        image = None if ref is None else cv2.imdecode(np.frombuffer(ref.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("best frame unavailable")
    cv2.rectangle(image, (int(obj.x1), int(obj.y1)), (int(obj.x2), int(obj.y2)), color=(0, 0, 255), thickness=2)
    for quality in (85, 70, 50):
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(jpg) <= SNAPSHOT_LIMIT:
            return jpg.tobytes()
    raise ValueError("snapshot over API limit")


def frame_size(frame: Frame):
    if frame.meta is not None:
        return frame.meta.size
    return (frame.image.shape[1], frame.image.shape[0]) if frame.image is not None else None


def normalised_bbox(obj: Obj, size) -> dict | None:
    if size is None:
        return None
    w, h = size
    x1, y1 = min(1.0, max(0.0, float(obj.x1 / w))), min(1.0, max(0.0, float(obj.y1 / h)))
    x2, y2 = min(1.0, max(0.0, float(obj.x2 / w))), min(1.0, max(0.0, float(obj.y2 / h)))
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
