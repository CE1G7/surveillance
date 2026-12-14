"""Turns a confirmed detection episode into a durable alert, a recording and a clip.

The worker hands over decisions only. On confirmation the manager assigns the
UUID, takes the best snapshot seen so far and queues the acceptance; a single
persistence thread writes alert and session to disk *before* the dispatcher can
see them, then appends the episode frames as they arrive. Sealed recordings are
encoded by a separate encoder thread. None of this runs on the inference thread,
and nothing here waits for the network.
"""
import io
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction

import av
import cv2
import numpy as np

from data import Frame, Obj
from eventbuffer import SNAPSHOT_LIMIT, EventBuffer, short

log = logging.getLogger(__name__)

SNAPSHOT_QUALITY = 85
FRAME_QUALITY = 90
BOX_COLOR = (255, 0, 0)  # blue in BGR, as the previous clips


@dataclass(eq=False)
class Session:
    """One alert: one UUID for one confirmed episode of one camera."""
    uid: uuid.UUID
    camera_id: int
    framebuffer: object
    last_id: int
    started: float              # monotonic, at confirmation
    accepted: threading.Event = field(default_factory=threading.Event)
    rejected: bool = False
    dropped: int = 0
    closed: bool = False


class EventManager:
    def __init__(self, buffer: EventBuffer, heartbeat, *, encoder=None, max_queued_frames: int = 600,
                 encode_retries: int = 2, encode_backoff_s: float = 5.0, idle_s: float = 5.0,
                 clock=time.time, monotonic=time.monotonic):
        self.buffer = buffer
        self.heartbeat = heartbeat
        self.encoder = encoder or encode_clip
        self.max_queued_frames = max_queued_frames
        self.encode_retries = encode_retries
        self.encode_backoff_s = encode_backoff_s
        self.idle_s = idle_s
        self.clock = clock
        self.monotonic = monotonic
        self._queue = deque()
        self._queued_frames = 0
        self._cv = threading.Condition()
        self._accepting = True
        self._draining = False
        self._deadline = None
        self._halt = threading.Event()
        self._threads = []
        self.persist_ms = deque(maxlen=1000)  # confirmation -> alert committed on disk
        self.stats = dict(alerts=0, lost_alerts=0, dropped_frames=0, clips=0, encode_failures=0)

    # --- lifecycle ------------------------------------------------------------

    def start(self, encode_workers: int = 1):
        threads = [threading.Thread(target=self._persist_loop, name="event-persist", daemon=True)]
        threads += [threading.Thread(target=self._encode_loop, name=f"event-encode-{n}", daemon=True)
                    for n in range(encode_workers)]
        self._threads += threads
        for t in threads:
            t.start()

    def stop(self, timeout: float = 10.0) -> bool:
        """Refuse new alerts, persist what is queued and let a running encode
        finish, all within ``timeout``. Unfinished work resumes on the next start."""
        self._deadline = self.monotonic() + timeout
        with self._cv:
            self._accepting = False
            self._draining = True
            self._cv.notify_all()
        self.buffer.notify()
        for t in self._threads:
            t.join(max(0.0, self._deadline - self.monotonic()))
        self._halt.set()
        with self._cv:
            self._cv.notify_all()
        self.buffer.notify()
        alive = [t.name for t in self._threads if t.is_alive()]
        if alive:
            log.warning("event manager stopped before finishing: %s", ", ".join(alive))
        return not alive

    # --- decisions from the worker (inference thread: no disk, no network) -----------

    def confirm(self, camera_id: int, framebuffer, detections: list[Frame]) -> Session:
        """Accept a confirmed episode. Never raises: the inference loop must go on."""
        session = Session(uuid.uuid4(), camera_id, framebuffer,
                          detections[-1].id if detections else -1, self.monotonic())
        try:
            best_frame, best = best_detection(detections)
            body = {
                "camera_id": camera_id,
                "detected_at": iso(detections[0].ts),
                "confidence": clamp(best.conf if best.conf is not None else 0.0),
                "bbox": normalised_bbox(best, best_frame.image),
                "zone_id": None,  # zones arrive in 1C
                "config_version": int(getattr(self.heartbeat, "config_version", 0) or 0),
                "snapshot_base64": None,
            }
            snapshot = None
            try:
                snapshot = snapshot_jpeg(best_frame, best)
            except Exception as e:
                log.error("event %s: snapshot failed (%s), alert kept without it", session.uid, short(e))
            frames = self._episode_frames(session, detections)
            fps = float(getattr(framebuffer, "fps", 0) or 24)
        except Exception:
            log.exception("could not build the alert for camera %s", camera_id)
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        with self._cv:
            if not self._accepting:
                session.rejected = True
                self.stats["lost_alerts"] += 1
                log.error("event %s refused: shutting down", session.uid)
                return session
            self._queue.append(("begin", session, (body, snapshot, fps)))
            self._enqueue_frames(session, frames)
            self._cv.notify_all()
        return session

    def extend(self, session: Session, frame: Frame):
        """Add a positive frame (and the captured frames before it) to the recording."""
        if session.rejected or session.closed:
            return
        frames = self._gap(session, frame.id) + [(frame.id, frame.image, frame.objs, None)]
        session.last_id = frame.id
        with self._cv:
            self._enqueue_frames(session, frames)
            self._cv.notify_all()

    def finish(self, session: Session, error: str | None = None):
        """End of the episode: seal the recording so it can be encoded."""
        if session.closed:
            return
        session.closed = True
        if session.rejected:
            return
        with self._cv:
            self._queue.append(("close", session, error))
            self._cv.notify_all()

    def _episode_frames(self, session, detections):
        """Candidate frames up to confirmation, with the captured frames between them."""
        frames = []
        for n, d in enumerate(detections):
            if n:
                frames += self._gap(session, d.id)
            frames.append((d.id, d.image, d.objs, None))
            session.last_id = d.id
        return frames

    def _gap(self, session, until):
        """Captured but not analysed frames: from the ring, without invented boxes."""
        first = session.last_id + 1
        if until <= first or not hasattr(session.framebuffer, "jpegs"):
            return []
        try:
            return [(i, None, None, jpeg) for i, jpeg in session.framebuffer.jpegs(first, until - 1)]
        except Exception as e:
            log.warning("event %s: frames %d-%d unavailable (%s)", session.uid, first, until - 1, short(e))
            return []

    def _enqueue_frames(self, session, frames):
        for item in frames:
            if self._queued_frames >= self.max_queued_frames:
                session.dropped += 1
                self.stats["dropped_frames"] += 1
                continue
            self._queued_frames += 1
            self._queue.append(("frame", session, item))

    # --- persistence thread ---------------------------------------------------------

    def _persist_loop(self):
        while not self._halt.is_set():
            with self._cv:
                while not self._queue:
                    if self._draining or self._halt.is_set():
                        return
                    self._cv.wait(self.idle_s)
                if self._draining and self.monotonic() >= self._deadline:
                    log.error("%d recording items not persisted before shutdown", len(self._queue))
                    return
                kind, session, item = self._queue.popleft()
                if kind == "frame":
                    self._queued_frames -= 1
            try:
                self._persist(kind, session, item)
            except Exception:
                log.exception("event %s: persisting %s failed", session.uid, kind)

    def process_queue(self) -> int:
        """Persist everything queued, on the calling thread (tests, final drain)."""
        done = 0
        while True:
            with self._cv:
                if not self._queue:
                    return done
                kind, session, item = self._queue.popleft()
                if kind == "frame":
                    self._queued_frames -= 1
            try:
                self._persist(kind, session, item)
            except Exception:
                log.exception("event %s: persisting %s failed", session.uid, kind)
            done += 1

    def _persist(self, kind, session, item):
        if kind == "begin":
            body, snapshot, fps = item
            try:
                self.buffer.begin(session.uid, body, snapshot, created=self.clock(), fps=fps)
            except BufferError as e:
                session.rejected = True
                self.stats["lost_alerts"] += 1
                log.error("event %s NOT accepted: %s", session.uid, e)
                return
            except Exception:
                session.rejected = True
                self.stats["lost_alerts"] += 1
                raise
            elapsed = (self.monotonic() - session.started) * 1000
            self.persist_ms.append(elapsed)
            self.stats["alerts"] += 1
            session.accepted.set()
            log.info("event %s: alert for camera %s accepted on disk in %.0f ms",
                     session.uid, session.camera_id, elapsed)
        elif session.rejected:
            return
        elif kind == "frame":
            frame_id, image, objs, jpeg = item
            data = jpeg if jpeg is not None else annotated_jpeg(image, objs)
            try:
                if data is None:
                    raise BufferError("frame could not be encoded")
                self.buffer.append(session.uid, frame_id, np.asarray(data, np.uint8).tobytes()
                                   if not isinstance(data, bytes) else data)
            except BufferError:
                with self._cv:
                    session.dropped += 1
                    self.stats["dropped_frames"] += 1
        elif kind == "close":
            if session.dropped:
                log.warning("event %s: %d frames missing from the recording", session.uid, session.dropped)
            self.buffer.close(session.uid, item, dropped=session.dropped)

    # --- encoder thread -----------------------------------------------------------------

    def _encode_loop(self):
        while not self._halt.is_set():
            if self._draining:
                return  # a sealed recording is encoded after the restart
            seen = self.buffer.version
            if not self.encode_once():
                due = self.buffer.next_due("encode")
                timeout = self.idle_s if due is None else min(self.idle_s, max(0.0, due - self.clock()))
                self.buffer.wait(seen, timeout)

    def encode_once(self) -> bool:
        job = self.buffer.reserve("encode")
        if job is None:
            return False
        state = job.state
        try:
            frames = job.frames()
            if not frames:
                raise ValueError("no frames persisted")
            started = self.monotonic()
            data = self.encoder(frames, state["fps"], state.get("quality", 0))
            partial = bool(state.get("interrupted") or state.get("dropped"))
            if self.buffer.publish(job, data, partial=partial):
                self.stats["clips"] += 1
                log.info("event %s: %s clip ready (%d frames, %d bytes, %.0f ms)", job.uid,
                         "partial" if partial else "complete", len(frames), len(data),
                         (self.monotonic() - started) * 1000)
        except BufferError as e:
            self.buffer.complete(job, error=short(e), retry_at=self.clock() + 60)
        except Exception as e:
            self.stats["encode_failures"] += 1
            terminal = not job.frames() or state["attempts"]["encode"] > self.encode_retries
            log.error("event %s: encoding failed (%s)%s", job.uid, short(e), ", giving up" if terminal else "")
            self.buffer.complete(job, error=f"encode: {short(e)}",
                                 retry_at=None if terminal else self.clock() + self.encode_backoff_s)
        return True


# --- media helpers ---------------------------------------------------------------------

def encode_clip(paths, fps, quality=0) -> bytes:
    """H.264/MP4 from persisted JPEG frames, one frame in memory at a time.
    ``quality`` > 0 halves the resolution per step (after a 413)."""
    buf = io.BytesIO()
    stream = None
    with av.open(buf, mode="w", format="mp4") as container:
        for path in paths:
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if stream is None:
                h, w = image.shape[:2]
                scale = 0.5 ** quality
                w, h = max(2, int(w * scale)), max(2, int(h * scale))
                stream = container.add_stream("h264", rate=Fraction(float(fps)).limit_denominator(1001))
                stream.width, stream.height = w - w % 2, h - h % 2  # yuv420p needs even sizes
                stream.pix_fmt = "yuv420p"
            if image.shape[:2] != (stream.height, stream.width):
                image = cv2.resize(image, (stream.width, stream.height), interpolation=cv2.INTER_AREA)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                container.mux(packet)
        if stream is None:
            raise ValueError("no decodable frames")
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def annotated_jpeg(image, objs, quality=FRAME_QUALITY):
    if image is None:
        return None
    painted = image.copy()
    for o in objs or []:
        cv2.rectangle(painted, (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2)), color=BOX_COLOR, thickness=1)
    ok, jpg = cv2.imencode(".jpg", painted, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpg.tobytes() if ok else None


def snapshot_jpeg(frame: Frame, obj: Obj) -> bytes:
    """JPEG (quality 85) of the best frame with its box drawn, within the API limit."""
    image = frame.image.copy()
    cv2.rectangle(image, (int(obj.x1), int(obj.y1)), (int(obj.x2), int(obj.y2)), color=(0, 0, 255), thickness=2)
    for quality in (SNAPSHOT_QUALITY, 70, 50):
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("could not encode snapshot")
        if len(jpg) <= SNAPSHOT_LIMIT:
            return jpg.tobytes()
    raise ValueError("snapshot over the API limit")


def best_detection(detections: list[Frame]) -> tuple[Frame, Obj]:
    """The most confident box seen in the episode so far, and the frame it is in."""
    pairs = [(f, o) for f in detections for o in (f.objs or [])]
    if not pairs:
        raise ValueError("event has no detections")
    return max(pairs, key=lambda p: p[1].conf if p[1].conf is not None else -1)


def iso(ts: float | None) -> str:
    moment = datetime.fromtimestamp(ts, timezone.utc) if ts is not None else datetime.now(timezone.utc)
    return moment.isoformat()


def clamp(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def normalised_bbox(obj: Obj, image) -> dict:
    """Pixels -> 0..1 of the frame, top-left origin, as x/y/w/h."""
    h, w = image.shape[:2]
    x1, y1 = clamp(obj.x1 / w), clamp(obj.y1 / h)
    x2, y2 = clamp(obj.x2 / w), clamp(obj.y2 / h)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
