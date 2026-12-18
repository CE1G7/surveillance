"""Turns confirmed episodes into immediate Phase A alerts and bounded MP4 clips."""
import logging
import os
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial

import cv2
import numpy as np

from data import Frame, JpegRef, Obj
from encoder import ClipFrame, Encoder, encode_clip
from eventbuffer import SNAPSHOT_LIMIT, EventBuffer

log = logging.getLogger(__name__)
PRE_EVENT_SECONDS = float(os.environ.get("PRE_EVENT_SECONDS", "3"))
MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", "15"))


@dataclass(eq=False)
class Session:
    uid: uuid.UUID
    camera_id: int
    framebuffer: object
    started_mono: float
    fps: float = 24.0
    epoch: int | None = None
    size: tuple | None = None
    boxes_by_key: dict = field(default_factory=dict)
    fallback_frames: list[ClipFrame] = field(default_factory=list)
    sealed: bool = False
    rejected: bool = False


def _boxes(objs) -> tuple:
    return tuple((float(o.x1), float(o.y1), float(o.x2), float(o.y2)) for o in objs)


class EventManager:
    """Persists Phase A alerts immediately on disk and seals bounded clips into ``Encoder``."""

    def __init__(self, buffer: EventBuffer, heartbeat, *, encoder=None, encode_queue: Encoder | None = None,
                 pre_event_s: float = PRE_EVENT_SECONDS, max_clip_s: float = MAX_CLIP_SECONDS,
                 monotonic=time.monotonic):
        self.buffer, self.heartbeat, self.encoder = buffer, heartbeat, encoder or encode_clip
        self.encode_queue = encode_queue or Encoder(name="event-encoder")
        self.pre_event_s, self.max_clip_s, self.monotonic = float(pre_event_s), float(max_clip_s), monotonic
        self.stats, self._lock, self._sessions, self._stopping = Counter(), threading.Lock(), [], threading.Event()

    def start(self) -> None:
        self._stopping.clear()
        self.encode_queue.start()

    def stop(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._stopping.set()
        with self._lock:
            pending = list(self._sessions)
        for s in pending:
            self._seal(s)
        return self.encode_queue.stop(max(0.0, deadline - time.monotonic()))

    def confirm(self, camera_id: int, framebuffer, detections: list[Frame], *,
                zone_id: str | None = None, config_version: int | None = None) -> Session:
        now = float(self.monotonic())
        session = Session(uuid.uuid4(), camera_id, framebuffer, now, fps=float(getattr(framebuffer, "fps", 0) or 24.0))
        if self._stopping.is_set():
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        try:
            pairs = [(f, o) for f in detections for o in (f.objs or [])]
            if not pairs:
                raise ValueError("event has no detections")
            best_f, best = max(pairs, key=lambda p: p[1].conf if p[1].conf is not None else -1)
            ts = detections[0].ts
            size = (best_f.meta.size if best_f.meta else (best_f.image.shape[1], best_f.image.shape[0]) if best_f.image is not None else None)
            payload = {
                "camera_id": camera_id, "zone_id": zone_id, "snapshot_base64": None,
                "detected_at": (datetime.fromtimestamp(ts, timezone.utc) if ts is not None else datetime.now(timezone.utc)).isoformat(),
                "confidence": min(1.0, max(0.0, float(best.conf or 0.0))), "bbox": normalised_bbox(best, size),
                "config_version": int(config_version if config_version is not None else getattr(self.heartbeat, "config_version", 0) or 0),
            }
            snap = None
            try:
                ref = best_f.jpeg or (framebuffer.find(best_f.meta.key) if best_f.meta and hasattr(framebuffer, "find") else None)
                snap = snapshot_jpeg(best_f, best, ref)
            except Exception as e:
                log.warning("event %s: snapshot failed (%s), sending alert without snapshot", session.uid, e)
            self.buffer.create_alert(session.uid, payload, snap)
            self.stats["alerts"] += 1
            if (metas := [f.meta for f in detections if f.meta is not None]) and hasattr(framebuffer, "window"):
                session.epoch, session.size, session.started_mono = metas[0].stream_epoch, metas[0].size, metas[0].captured_mono - self.pre_event_s
                for f in detections:
                    if f.meta is not None and f.objs is not None:
                        session.boxes_by_key[f.meta.key] = _boxes(f.objs)
            else:
                for idx, f in enumerate(detections):
                    jpg = f.jpeg.data if f.jpeg is not None else (cv2.imencode(".jpg", f.image)[1].tobytes() if f.image is not None else None)
                    if jpg is not None:
                        session.fallback_frames.append(ClipFrame(jpg, now + idx / max(1.0, session.fps), _boxes(f.objs) if f.objs else None))
        except Exception:
            log.exception("could not build the alert for camera %s", camera_id)
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        with self._lock:
            self._sessions.append(session)
            seal_now = self._stopping.is_set()
        if seal_now:
            self._seal(session)
        return session

    def extend(self, session: Session, frame: Frame) -> None:
        if session is None or session.rejected or session.sealed:
            return
        with self._lock:
            if session.sealed:
                return
            meta = getattr(frame, "meta", None)
            now_mono = meta.captured_mono if meta is not None else float(self.monotonic())
            if meta is not None and frame.objs is not None:
                session.boxes_by_key[meta.key] = _boxes(frame.objs)
            seal_now = (now_mono - session.started_mono) >= self.max_clip_s
        if seal_now:
            self._seal(session)

    def finish(self, session: Session) -> None:
        self._seal(session)

    def _seal(self, session: Session) -> None:
        if session is None or session.rejected:
            return
        with self._lock:
            if session.sealed:
                return
            session.sealed = True
            if session in self._sessions:
                self._sessions.remove(session)
            boxes_by_key = dict(session.boxes_by_key)
        limit_t = session.started_mono + self.max_clip_s
        if session.epoch is not None and hasattr(session.framebuffer, "window"):
            refs = [r for r in session.framebuffer.window(session.epoch, session.started_mono, limit_t)[0]
                    if session.size is None or r.meta.size == session.size]
            frames = [ClipFrame(r.data, r.meta.captured_mono, boxes_by_key.get(r.key)) for r in refs]
        else:
            frames = list(session.fallback_frames)
        if not frames:
            self.buffer.mark_clip_failed(session.uid, "no frames collected")
        elif not self.encode_queue.submit(partial(self._encode_job, session.uid, frames, session.fps, limit_t)):
            self.stats["encode_failures"] += 1
            self.buffer.mark_clip_failed(session.uid, "encode queue full")

    def _encode_job(self, uid: uuid.UUID, frames: list[ClipFrame], fps: float, limit_t: float) -> None:
        tmp = self.buffer.dir / f".{uid}.clip.tmp.mp4"
        try:
            res = self.encoder(frames, tmp, fps=fps, limit_t=limit_t)
            if self.buffer.attach_clip(uid, tmp):
                self.stats["clips"] += 1
                log.info("event %s: clip ready (%d frames, %d bytes, %.0f ms)", uid,
                         getattr(res, "frames", len(frames)), getattr(res, "size", 0), getattr(res, "encode_ms", 0.0))
        except Exception as e:
            self.stats["encode_failures"] += 1
            log.error("event %s: clip encoding failed (%s)", uid, e)
            self.buffer.mark_clip_failed(uid, str(e))
        finally:
            tmp.unlink(missing_ok=True)


def snapshot_jpeg(frame: Frame, obj: Obj, ref: JpegRef | None = None) -> bytes:
    ref = ref if ref is not None else frame.jpeg
    image = (frame.image.copy() if frame.image is not None
             else cv2.imdecode(np.frombuffer(ref.data, np.uint8), cv2.IMREAD_COLOR) if ref is not None else None)
    if image is None:
        raise ValueError("best frame unavailable")
    cv2.rectangle(image, (int(obj.x1), int(obj.y1)), (int(obj.x2), int(obj.y2)), color=(0, 0, 255), thickness=2)
    for quality in (85, 70, 50):
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(jpg) <= SNAPSHOT_LIMIT:
            return jpg.tobytes()
    raise ValueError("snapshot over API limit")


def normalised_bbox(obj: Obj, size) -> dict | None:
    if size is None:
        return None
    w, h = size
    x1, y1 = min(1.0, max(0.0, float(obj.x1 / w))), min(1.0, max(0.0, float(obj.y1 / h)))
    x2, y2 = min(1.0, max(0.0, float(obj.x2 / w))), min(1.0, max(0.0, float(obj.y2 / h)))
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
