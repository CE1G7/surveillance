"""Turns a confirmed detection episode into a durable alert, a recording and a clip.

The worker hands over decisions only. On confirmation the manager assigns the
UUID, picks the best snapshot seen so far and queues the acceptance; a dedicated
alert thread writes alert and session to disk *before* the dispatcher can
see them. Nothing here runs network I/O, and nothing on the inference thread
touches the disk or decodes an image.

Recording windows (one per session) take their frames from the camera's ring of
immutable JPEG references:

* at confirmation the frames from ``PRE_EVENT_SECONDS`` before the first valid hit
  are *pinned*, so they survive the ring; every later frame of the same stream
  epoch follows, pinned until it is persisted;
* boxes are attached only to the JPEG with the same ``(camera, epoch, frame_id)``.
  A frame never analysed is recorded without boxes and counted; while its result
  may still arrive the window waits for it at most ``RESULT_WAIT_SECONDS``;
* the window seals after ``MAX_CLIP_SECONDS`` (preroll included) or
  ``POST_EMPTY_SECONDS`` without presence of its episode, whichever comes first,
  and also on a new stream epoch, new dimensions, a stream that stops or shutdown,
  even without new frames. A long episode keeps one alert and one clip;
* overlapping windows of a camera share the same references (memory counted once)
  and the same persisted files (hard links).

Sealed recordings are encoded by a bounded single consumer (``encoder.Encoder``):
the dispatcher only reserves what the encoder admits, by jobs and bytes; the rest
waits on disk. When the encoder is full the dispatcher sleeps until it frees
capacity (no polling, no manifest rewritten for a job that was not admitted).

Admission to the persistence queue is bounded for alerts too: at most
``MAX_PENDING_SESSIONS`` sessions are accepted and not yet closed on disk, and the
pinned snapshot of each pending alert is counted in ``queued_bytes``. Evidence
frames may only use the budget minus ``alert_reserve_bytes``, which is kept for
the snapshots of new alerts. The evidence writer can finish older recordings
during an alert burst. Each session's frames and close stay in order and count
against the same limits while waiting for the alert to reach disk.
"""
import contextlib
import logging
import os
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial

import cv2
import numpy as np

from data import Frame, Obj
from encoder import ClipFrame, Encoder, encode_clip
from eventbuffer import CLIP_LIMIT, CLIP_PART, SNAPSHOT_LIMIT, EventBuffer, short
from framebuffer import UNRESOLVED

log = logging.getLogger(__name__)

PRE_EVENT_SECONDS = float(os.environ.get("PRE_EVENT_SECONDS", "3"))
MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", "15"))
POST_EMPTY_SECONDS = float(os.environ.get("POST_EMPTY_SECONDS", "3"))
RESULT_WAIT_SECONDS = float(os.environ.get("RESULT_WAIT_SECONDS", "2"))
MAX_QUEUED_FRAMES = int(os.environ.get("MAX_QUEUED_FRAMES", "4096"))
MAX_QUEUED_BYTES = int(os.environ.get("MAX_QUEUED_BYTES", str(64 * 1024**2)))
MAX_PENDING_SESSIONS = int(os.environ.get("MAX_PENDING_SESSIONS", "256"))
ALERT_SLOT_WAIT_S = 2.0  # let a confirmed recording close when all event slots are occupied
SNAPSHOT_QUALITY = 85
FRAME_QUALITY = 90
IDLE_GRACE_S = 0.25   # a stream that stopped: frames captured before this would already be here
LINK_CACHE = 4096
EPSILON_S = 1e-6      # below one PTS tick: a frame at the limit itself is outside the clip
DISPATCH_BACKOFF_S = 0.05      # first wait after an unexpected dispatcher error (doubles)
DISPATCH_BACKOFF_MAX_S = 5.0
MIN_WAIT_S = 0.01              # never wait 0 s for a due time already reached (no tight loop)
BUDGET_RETRIES = 3             # encodes refused for disk room before the recording is given up


@dataclass(eq=False)
class Window:
    """The recording of one session: which frames, until when, and what is missing."""
    fb: object
    epoch: int
    size: tuple
    first_hit: float              # monotonic capture time of the first valid hit
    last_hit: float               # ... of the latest presence of this episode
    preroll_complete: bool
    preroll_s: float
    pending: deque                # pinned references not yet finalised, oldest first
    cursor: int                   # newest frame id taken from the ring
    first_t: float | None = None
    last_t: float | None = None
    last_id: int | None = None
    frames: int = 0
    unanalysed: int = 0           # recorded without boxes: never analysed or result too late
    result_timeouts: int = 0
    missing: int = 0              # ids absent from the recording (failed JPEG, evicted)
    episode_over: bool = False
    sealed: bool = False
    reason: str | None = None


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
    window: Window | None = None


class EventManager:
    def __init__(self, buffer: EventBuffer, heartbeat, *, encoder=None, encode_queue: Encoder | None = None,
                 backends=None, max_queued_frames: int = MAX_QUEUED_FRAMES,
                 max_queued_bytes: int = MAX_QUEUED_BYTES, max_pending_sessions: int = MAX_PENDING_SESSIONS,
                 alert_reserve_bytes: int | None = None, budget_retries: int = BUDGET_RETRIES,
                 encode_retries: int = 2,
                 encode_backoff_s: float = 5.0, idle_s: float = 5.0, tick_s: float = 0.1,
                 pre_event_s: float = PRE_EVENT_SECONDS, max_clip_s: float = MAX_CLIP_SECONDS,
                 post_empty_s: float = POST_EMPTY_SECONDS, result_wait_s: float = RESULT_WAIT_SECONDS,
                 clock=time.time, monotonic=time.monotonic):
        self.buffer = buffer
        self.heartbeat = heartbeat
        self.stats = dict(alerts=0, lost_alerts=0, refused_alerts=0, dropped_frames=0, dropped_snapshots=0,
                          clips=0, encode_failures=0, encode_deferred=0, dispatch_errors=0,
                          fallbacks=0, recorded_frames=0, unanalysed_frames=0, missing_frames=0,
                          corrupt_frames=0, peak_pending_sessions=0, peak_queued_frames=0, peak_queued_bytes=0)
        self.encoder = encoder or partial(encode_clip, backends=backends, stats=self.stats)
        self.encode_queue = encode_queue or Encoder(name="event-encoder")
        self.max_queued_frames = max_queued_frames
        self.max_queued_bytes = max_queued_bytes
        self.max_pending_sessions = max(1, int(max_pending_sessions))
        # Bytes evidence frames may never take: room for the snapshots of new alerts.
        self.alert_reserve_bytes = (max_queued_bytes // 8 if alert_reserve_bytes is None
                                    else max(0, min(int(alert_reserve_bytes), max_queued_bytes)))
        self.budget_retries = budget_retries
        self.encode_retries = encode_retries
        self.encode_backoff_s = encode_backoff_s
        self.idle_s = idle_s
        self.tick_s = tick_s
        self.pre_event_s = pre_event_s
        self.max_clip_s = max_clip_s
        self.post_empty_s = post_empty_s
        self.result_wait_s = result_wait_s
        self.clock = clock
        self.monotonic = monotonic
        self._queue = deque()    # frames and closes, in order
        self._alerts = deque()   # pending alerts ("begin"), independent of the evidence backlog
        self._waiting = {}       # session -> evidence waiting for its own begin
        self._pending = set()    # sessions accepted and not yet closed on disk
        self._queued_frames = 0
        self._queued_refs = {}   # JpegRef -> entries in the queue: bytes are counted once
        self._queued_bytes = 0
        self._windows = []       # sessions with an open recording window
        self._links = OrderedDict()  # frame key -> first persisted file (hard-link source)
        self._cv = threading.Condition()
        self._record_lock = threading.Lock()
        self._accepting = True
        self._draining = False
        self._deadline = None
        self._stopping = threading.Event()
        self._halt = threading.Event()
        self._threads = []
        self.persist_ms = deque(maxlen=1000)  # confirmation -> alert committed on disk
        self.seals = Counter()                # why recording windows closed
        self._refused = False
        self._refused_bytes = 0

    # --- lifecycle ------------------------------------------------------------

    def start(self, encode_workers: int = 1):
        if encode_workers != 1:
            raise ValueError("one encoding consumer: admission is bounded by jobs and bytes")
        threads = [threading.Thread(target=self._persist_loop, args=(self._alerts,), name="event-alert", daemon=True),
                   threading.Thread(target=self._persist_loop, args=(self._queue,), name="event-persist", daemon=True),
                   threading.Thread(target=self._record_loop, name="event-record", daemon=True),
                   threading.Thread(target=self._encode_loop, name="event-encode", daemon=True)]
        self._threads += threads
        for t in threads:
            t.start()
        self.encode_queue.start()
        self._threads.append(self.encode_queue._thread)

    def stop(self, timeout: float = 10.0) -> bool:
        """Refuse new alerts, seal every open recording, persist what is queued and
        let a running encode finish, all within ``timeout``. Unfinished work resumes
        on the next start."""
        self._deadline = self.monotonic() + timeout
        with self._cv:
            self._accepting = False
        self._stopping.set()
        with self._record_lock:
            with self._cv:
                sessions = list(self._windows)
            for session in sessions:
                try:
                    self._advance(session, self.monotonic(), final=True)
                    if not session.window.sealed:
                        self._seal(session, "stop")
                except Exception:
                    log.exception("event %s: sealing at shutdown failed", session.uid)
        with self._cv:
            self._draining = True
            self._cv.notify_all()
        self.buffer.notify()
        encoder_idle = self.encode_queue.stop(max(0.0, self._deadline - self.monotonic()))
        for t in self._threads:
            t.join(max(0.0, self._deadline - self.monotonic()))
        self._halt.set()
        with self._cv:
            self._cv.notify_all()
        self.buffer.notify()
        alive = [t.name for t in self._threads if t.is_alive()] + ([] if encoder_idle else ["encoder"])
        if alive:
            log.warning("event manager stopped before finishing: %s", ", ".join(alive))
        return not alive

    # --- decisions from the worker (inference thread: no disk, no network) -----------

    def confirm(self, camera_id: int, framebuffer, detections: list[Frame], *, zone_id: str | None = None,
                config_version: int | None = None, admit=None, admit_lock=None) -> Session:
        """Accept a confirmed episode. Never raises: the inference loop must go on.

        ``detections`` are the hits that confirmed it, oldest first (the first one
        is ``detected_at``); ``zone_id`` and ``config_version`` are those of the
        configuration the decision was taken under. Optional ``admit`` (guarded by
        optional leaf lock ``admit_lock``) is checked atomically with enqueueing
        under ``_cv``, so a fenced worker never admits an alert after ``stop()``."""
        session = Session(uuid.uuid4(), camera_id, framebuffer,
                          detections[-1].id if detections else -1, self.monotonic())
        if admit is not None and not admit():
            session.rejected = True
            return session
        window = snap_ref = None
        try:
            best_frame, best = best_detection(detections)
            body = {
                "camera_id": camera_id,
                "detected_at": iso(detections[0].ts),
                "confidence": clamp(best.conf if best.conf is not None else 0.0),
                "bbox": normalised_bbox(best, frame_size(best_frame)),
                "zone_id": zone_id,
                "config_version": int(config_version if config_version is not None
                                      else getattr(self.heartbeat, "config_version", 0) or 0),
                "snapshot_base64": None,
            }
            fps = float(getattr(framebuffer, "fps", 0) or 24)
            window = self._open_window(framebuffer, detections)
            if (best_frame.image is None and best_frame.meta is not None and hasattr(framebuffer, "find")
                    and getattr(best_frame.meta, "capture", None) == getattr(framebuffer, "capture_id", None)):
                snap_ref = framebuffer.find(best_frame.meta.key)
                if snap_ref is not None:
                    framebuffer.pin([snap_ref])
            frames = [] if window is not None else self._direct_frames(detections)
        except Exception:
            log.exception("could not build the alert for camera %s", camera_id)
            self._release_window(window)
            session.rejected = True
            self.stats["lost_alerts"] += 1
            return session
        dropped_snap = False
        fenced = False
        admitted = False
        with self._cv:
            if not self._accepting:
                session.rejected = True
                self.stats["lost_alerts"] += 1
                log.error("event %s refused: shutting down", session.uid)
            elif len(self._pending) >= self.max_pending_sessions:
                session.rejected = True
                self.stats["lost_alerts"] += 1
                self.stats["refused_alerts"] += 1
                log.error("event %s refused: %d alerts already waiting for the disk", session.uid,
                          len(self._pending))
            else:
                accounted_snap = None
                if snap_ref is not None:
                    if self._account(snap_ref, priority=True):
                        accounted_snap = snap_ref
                    else:
                        # Not even the alert reserve has room: the alert goes on without it.
                        framebuffer.unpin([snap_ref])
                        snap_ref = None
                        self.stats["dropped_snapshots"] += 1
                        dropped_snap = True
                with (admit_lock if admit_lock is not None else contextlib.nullcontext()):
                    if admit is not None and not admit():
                        fenced = True
                        session.rejected = True
                        if accounted_snap is not None:
                            self._unaccount(accounted_snap)
                    else:
                        admitted = True
                        self._pending.add(session)
                        self._waiting[session] = deque()
                        self.stats["peak_pending_sessions"] = max(self.stats["peak_pending_sessions"], len(self._pending))
                        self._alerts.append(("begin", session, (body, best_frame, best, snap_ref, fps)))
                        if window is not None:
                            session.window = window
                            self._windows.append(session)
                        for frame in frames:
                            self._enqueue(session, ("image", frame))
                        self._cv.notify_all()
        if dropped_snap:
            log.warning("event %s: snapshot dropped, persistence queue full", session.uid)
        if admitted:
            return session
        if fenced:
            log.info("event %s refused: camera %s fenced before admission", session.uid, camera_id)
        self._release_window(window)
        if snap_ref is not None:
            framebuffer.unpin([snap_ref])
        return session

    def extend(self, session: Session, frame: Frame):
        """Presence of the episode in ``frame``: keeps its recording open."""
        if session.rejected or session.closed:
            return
        session.last_id = frame.id
        window = session.window
        if window is not None:
            meta = frame.meta
            if not window.sealed and meta is not None and meta.stream_epoch == window.epoch:
                window.last_hit = max(window.last_hit, meta.captured_mono)
            return
        with self._cv:
            self._enqueue(session, ("image", frame))
            self._cv.notify_all()

    def finish(self, session: Session, error: str | None = None):
        """End of the episode. A window still records its post-roll, then seals."""
        if session.closed:
            return
        session.closed = True
        if session.rejected:
            return
        with self._cv:
            if session.window is not None:
                session.window.episode_over = True
                return
            self._waiting.get(session, self._queue).append(("close", session, (error, None)))
            self._cv.notify_all()

    def _open_window(self, fb, detections):
        if not all(hasattr(fb, a) for a in ("window", "pin", "refs_since", "analysis")):
            return None
        metas = [d.meta for d in detections if d.meta is not None]
        if not metas or getattr(metas[0], "capture", None) != getattr(fb, "capture_id", None):
            return None  # no ring, or hits of another capture session: never mix them
        first = metas[0]
        epoch = first.stream_epoch
        refs, complete = fb.window(epoch, first.captured_mono - self.pre_event_s)
        fb.pin(refs)
        preroll = max(0.0, first.captured_mono - refs[0].meta.captured_mono) if refs else 0.0
        if not complete:
            log.info("camera %s: preroll incomplete (%.2fs of %.2fs available)",
                     first.camera_id, preroll, self.pre_event_s)
        return Window(fb, epoch, first.size, first.captured_mono,
                      max(m.captured_mono for m in metas if m.stream_epoch == epoch),
                      complete, preroll, deque(refs),
                      refs[-1].meta.frame_id if refs else first.frame_id - 1)

    def _release_window(self, window):
        if window is not None and window.pending:
            refs = list(window.pending)
            window.pending.clear()
            window.fb.unpin(refs)

    @staticmethod
    def _direct_frames(detections):
        """No ring to record from (tests, tools): the analysed frames themselves."""
        return [d for d in detections if d.image is not None or d.jpeg is not None]

    def _account(self, ref, priority=False) -> bool:
        """Called with ``_cv`` held: count ``ref`` in the queue (its bytes once). Evidence
        may not use ``alert_reserve_bytes``; an alert's snapshot (``priority``) may."""
        n = self._queued_refs.get(ref, 0)
        if n == 0:
            limit = self.max_queued_bytes - (0 if priority else self.alert_reserve_bytes)
            if self._queued_bytes + ref.nbytes > limit:
                return False
            self._queued_bytes += ref.nbytes
        self._queued_refs[ref] = n + 1
        self.stats["peak_queued_bytes"] = max(self.stats["peak_queued_bytes"], self._queued_bytes)
        return True

    def _unaccount(self, ref):
        n = self._queued_refs[ref] - 1
        if n:
            self._queued_refs[ref] = n
        else:
            del self._queued_refs[ref]
            self._queued_bytes -= ref.nbytes

    def _enqueue(self, session, item):
        """Called with ``_cv`` held. Bounded by entries and by unique bytes."""
        ref = item[1] if item[0] == "ref" else None
        if self._queued_frames >= self.max_queued_frames or (ref is not None and not self._account(ref)):
            session.dropped += 1
            self.stats["dropped_frames"] += 1
            if ref is not None:
                item[3].unpin([ref])
            return False
        self._queued_frames += 1
        self.stats["peak_queued_frames"] = max(self.stats["peak_queued_frames"], self._queued_frames)
        self._waiting.get(session, self._queue).append(("frame", session, item))
        return True

    def _dequeued(self, kind, item):
        """Called with ``_cv`` held, for every item leaving the queue."""
        if kind == "begin":
            if item[3] is not None:
                self._unaccount(item[3])
            return
        if kind != "frame":
            return
        self._queued_frames -= 1
        if item[0] == "ref":
            self._unaccount(item[1])

    def _pop(self, queue):
        """Called with ``_cv`` held and something queued."""
        kind, session, item = queue.popleft()
        self._dequeued(kind, item)
        return kind, session, item

    def _queued(self):
        return bool(self._alerts or self._queue)

    # --- recording windows ------------------------------------------------------------

    def _record_loop(self):
        while not self._stopping.is_set():
            try:
                self.record_once()
            except Exception:
                log.exception("recording windows failed")
            self._stopping.wait(self.tick_s)

    def record_once(self, now=None) -> int:
        """Advance every open window (recorder thread, or tests). Returns progress."""
        with self._record_lock:
            now = self.monotonic() if now is None else now
            with self._cv:
                sessions = list(self._windows)
            done = 0
            for session in sessions:
                try:
                    done += self._advance(session, now)
                except Exception:
                    log.exception("event %s: recording failed, sealing it", session.uid)
                    if not session.window.sealed:
                        self._seal(session, "error")
            return done

    def _advance(self, session, now, final=False) -> int:
        w = session.window
        if w.sealed:
            return 0
        if session.rejected:
            self._seal(session, "rejected")
            return 1
        fb = w.fb
        new = fb.refs_since(w.cursor)
        if new:
            fb.pin(new)
            w.pending.extend(new)
            w.cursor = new[-1].meta.frame_id
        done = 0
        while w.pending:
            ref = w.pending[0]
            meta = ref.meta
            if meta.stream_epoch != w.epoch:
                self._seal(session, "epoch")
                return done + 1
            if meta.size != w.size:
                self._seal(session, "dimensions")
                return done + 1
            if w.first_t is not None and meta.captured_mono - w.first_t >= self.max_clip_s - EPSILON_S:
                self._seal(session, "max_duration")
                return done + 1
            state = fb.analysis(ref)
            if state in UNRESOLVED and not final and now - meta.captured_mono < self.result_wait_s:
                break  # its result may still arrive: wait, bounded by result_wait_s
            if meta.captured_mono > w.last_hit + self.post_empty_s:
                self._seal(session, "post_empty")
                return done + 1
            w.pending.popleft()
            objs = state if isinstance(state, tuple) else None
            if objs is None:
                w.unanalysed += 1
                w.result_timeouts += state in UNRESOLVED
            if w.last_id is not None and meta.frame_id > w.last_id + 1:
                w.missing += meta.frame_id - w.last_id - 1
            w.last_id = meta.frame_id
            if w.first_t is None:
                w.first_t = meta.captured_mono
            w.last_t = meta.captured_mono
            w.frames += 1
            with self._cv:
                self._enqueue(session, ("ref", ref, objs, fb))
                self._cv.notify_all()
            done += 1
        if w.pending:
            return done
        # Nothing left to finalise: close even if no frame arrives any more.
        if getattr(fb, "epoch", w.epoch) != w.epoch:
            self._seal(session, "epoch")
        elif now >= w.last_hit + self.post_empty_s + IDLE_GRACE_S:
            last_frame = getattr(fb, "last_frame_at", None)
            idle = last_frame is None or now - last_frame >= self.post_empty_s
            self._seal(session, "stream_idle" if idle else "post_empty")
        elif w.first_t is not None and now >= w.first_t + self.max_clip_s + IDLE_GRACE_S:
            self._seal(session, "max_duration")
        else:
            return done
        return done + 1

    def _seal(self, session, reason):
        w = session.window
        self._release_window(w)
        w.sealed, w.reason = True, reason
        self.seals[reason] += 1
        with self._cv:
            if session in self._windows:
                self._windows.remove(session)
            if session.rejected:
                self._pending.discard(session)
                return
            self.stats["recorded_frames"] += w.frames
            self.stats["unanalysed_frames"] += w.unanalysed
            self.stats["missing_frames"] += w.missing
            note = dict(reason=reason, frames=w.frames, unanalysed=w.unanalysed,
                        result_timeouts=w.result_timeouts, missing=w.missing, epoch=w.epoch,
                        episode_ended=w.episode_over,
                        width=w.size[0], height=w.size[1], preroll_requested_s=self.pre_event_s,
                        preroll_s=round(w.preroll_s, 3), preroll_complete=w.preroll_complete,
                        first_t=w.first_t, last_t=w.last_t,
                        limit_t=None if w.first_t is None else w.first_t + self.max_clip_s)
            self._waiting.get(session, self._queue).append(("close", session, (None, note)))
            self._cv.notify_all()
        log.info("event %s: recording sealed (%s, %d frames, %d without analysis, %d missing%s)",
                 session.uid, reason, w.frames, w.unanalysed, w.missing,
                 "" if w.preroll_complete else ", preroll incomplete")

    # --- persistence threads --------------------------------------------------------

    def _persist_loop(self, queue):
        while True:
            with self._cv:
                while not queue:
                    if self._draining and (queue is self._alerts or not self._waiting):
                        return
                    remaining = self._deadline - self.monotonic() if self._draining else None
                    if self._halt.is_set() or (remaining is not None and remaining <= 0):
                        self._drop_queue()
                        return
                    self._cv.wait(remaining)
                if self._draining and self.monotonic() >= self._deadline:
                    self._drop_queue()
                    return
                kind, session, item = self._pop(queue)
            self._run(kind, session, item)

    def _drop_queue(self):
        """Called with ``_cv`` held: release the references of what will not be written."""
        for items in self._waiting.values():
            self._queue.extend(items)
        self._waiting.clear()
        log.error("%d recording items not persisted before shutdown", len(self._queue) + len(self._alerts))
        while self._queued():
            kind, session, item = self._pop(self._alerts or self._queue)
            if kind in ("begin", "close"):
                self._pending.discard(session)
            if kind == "begin":
                session.rejected = True
                self.stats["lost_alerts"] += 1
            if kind == "frame" and item[0] == "ref":
                item[3].unpin([item[1]])
            elif kind == "begin" and item[3] is not None:
                session.framebuffer.unpin([item[3]])

    def process_queue(self) -> int:
        """Persist everything queued, on the calling thread (tests, final drain)."""
        done = 0
        while True:
            with self._cv:
                if not self._queued():
                    return done
                kind, session, item = self._pop(self._alerts or self._queue)
            self._run(kind, session, item)
            done += 1

    def _run(self, kind, session, item):
        try:
            self._persist(kind, session, item)
        except Exception:
            log.exception("event %s: persisting %s failed", session.uid, kind)
        finally:  # every pinned reference is released once its item is done
            if kind == "frame" and item[0] == "ref":
                item[3].unpin([item[1]])
            elif kind == "begin" and item[3] is not None:
                session.framebuffer.unpin([item[3]])
            if kind in ("begin", "close"):
                with self._cv:
                    if kind == "close" or session.rejected:
                        self._pending.discard(session)
                    if kind == "begin":
                        # Never let an alert waiting for a disk slot block the close
                        # of another session that can free that very slot.
                        self._queue.extend(self._waiting.pop(session, ()))
                        self._cv.notify_all()

    def _persist(self, kind, session, item):
        if kind == "begin":
            body, frame, obj, ref, fps = item
            snapshot = None
            try:
                snapshot = snapshot_jpeg(frame, obj, ref)
            except Exception as e:
                log.error("event %s: snapshot failed (%s), alert kept without it", session.uid, short(e))
            try:
                self.buffer.begin_when_available(session.uid, body, snapshot, created=self.clock(), fps=fps,
                                                 timeout=ALERT_SLOT_WAIT_S, stopping=self._stopping)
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
            self._persist_frame(session, item)
        elif kind == "close":
            error, note = item
            if session.dropped:
                log.warning("event %s: %d frames missing from the recording", session.uid, session.dropped)
            self.buffer.close(session.uid, error, dropped=session.dropped, note=note)

    def _persist_frame(self, session, item):
        link = None
        if item[0] == "ref":
            _, ref, objs, _ = item
            meta, data = ref.meta, ref.data
            frame_id = meta.frame_id
            info = dict(t=meta.captured_mono, utc=meta.captured_utc, epoch=meta.stream_epoch,
                        w=meta.width, h=meta.height, boxes=boxes_of(objs))
            if meta.pts is not None:
                info["pts"] = meta.pts
            link = self._links.get(meta.identity)  # same capture session only (P0: never reuse
                                                   # a file of an earlier worker of this camera)
        else:
            frame = item[1]
            meta = frame.meta
            frame_id = frame.id
            data = frame.jpeg.data if frame.jpeg is not None else raw_jpeg(frame.image)
            info = dict(t=meta.captured_mono if meta else None, boxes=boxes_of(frame.objs))
        try:
            if data is None:
                raise BufferError("frame could not be encoded")
            if self.buffer.append(session.uid, frame_id, data, info, link=link) and item[0] == "ref":
                self._links[meta.identity] = self.buffer.frame_path(session.uid, frame_id)
                self._links.move_to_end(meta.identity)
                while len(self._links) > LINK_CACHE:
                    self._links.popitem(last=False)
        except BufferError:
            with self._cv:
                session.dropped += 1
                self.stats["dropped_frames"] += 1

    # --- encoding: bounded dispatch to one consumer ------------------------------------------

    def _encode_loop(self):
        errors = 0
        while not self._halt.is_set():
            if self._draining:
                return  # a sealed recording is encoded after the restart
            try:
                self.encode_step()
                errors = 0
            except Exception:
                # Supervised: logged and counted, then retried with a bounded backoff.
                errors += 1
                self.stats["dispatch_errors"] += 1
                log.exception("encode dispatcher failed (%d in a row)", errors)
                self._halt.wait(min(DISPATCH_BACKOFF_MAX_S, DISPATCH_BACKOFF_S * 2 ** min(errors - 1, 16)))

    def encode_step(self):
        """One round of the dispatcher: dispatch, or sleep until something can change."""
        seen = self.buffer.version
        if self.dispatch_encode():
            return
        if self._refused:
            # Encoder full: sleep until it frees capacity (signalled by the encoder),
            # not until the recording's due time, which has already passed.
            wait = getattr(self.encode_queue, "wait_capacity", None)
            if wait is not None and not getattr(self.encode_queue, "closed", False):
                wait(self._refused_bytes, self.idle_s)
            else:  # no capacity signal (or a closed encoder): a bounded sleep, never a spin
                self._halt.wait(min(self.idle_s, DISPATCH_BACKOFF_MAX_S))
            return
        due = self.buffer.next_due("encode")
        timeout = self.idle_s if due is None else min(self.idle_s, max(MIN_WAIT_S, due - self.clock()))
        self.buffer.wait(seen, timeout)

    def dispatch_encode(self) -> bool:
        """Reserve the oldest sealed recording if the encoder admits it. False when
        nothing is due or the encoder is full (by jobs or bytes): it stays on disk,
        untouched (admission is checked before the lease, so no manifest is rewritten)."""
        self._refused = False
        self._refused_bytes = 0
        if not self.encode_queue.admits(0):
            self._refused = True
            self.stats["encode_deferred"] += 1
            return False
        peek = getattr(self.buffer, "peek", None)
        if peek is not None:
            nxt = peek("encode")
            if nxt is None:
                return False
            nbytes = int(nxt.get("bytes", 0))
            if not self.encode_queue.admits(nbytes):
                self._refused, self._refused_bytes = True, nbytes
                self.stats["encode_deferred"] += 1
                return False
        job = self.buffer.reserve("encode")
        if job is None:
            return False
        nbytes = int(job.state.get("bytes", 0))
        if not self.encode_queue.submit(partial(self._encode_job, job), nbytes,
                                        on_drop=partial(self.buffer.release, job)):
            self.buffer.release(job)
            self._refused, self._refused_bytes = True, nbytes
            self.stats["encode_deferred"] += 1
            return False
        return True

    def encode_once(self) -> bool:
        """Reserve and encode one sealed recording on the calling thread (tests)."""
        job = self.buffer.reserve("encode")
        if job is None:
            return False
        self._encode_job(job)
        return True

    def _encode_job(self, job):
        state = job.state
        tmp = job.path / CLIP_PART
        claimed = 0
        try:
            paths = job.frames()
            if not paths:
                raise ValueError("no frames persisted")
            index = job.index()
            frames = []
            for path in paths:
                entry = index.get(int(path.stem.split("-")[1]), {})
                boxes = entry.get("boxes")
                frames.append(ClipFrame(path, entry.get("t"),
                                        None if boxes is None else tuple(tuple(b) for b in boxes)))
            # Room for the MP4 while it is written: the margin this recording reserved
            # when its evidence was admitted is already counted; more is claimed only
            # when available. The real size is checked when the clip is published.
            estimate = min(CLIP_LIMIT, sum(p.stat().st_size for p in paths))
            claimed = self.buffer.claim_output(job, estimate)
            window = state.get("window") or {}
            started = self.monotonic()
            result = self.encoder(frames, tmp, fps=state["fps"], quality=state.get("quality", 0),
                                  limit_t=window.get("limit_t"))
            partial_clip = bool(state.get("interrupted") or state.get("dropped"))
            info = result.info() if hasattr(result, "info") else None
            reserved, claimed = claimed, 0
            if self.buffer.publish_file(job, tmp, info=info, partial=partial_clip, claimed=reserved):
                self.stats["clips"] += 1
                self.stats["corrupt_frames"] += getattr(result, "corrupt", 0)
                log.info("event %s: %s clip ready (%s, %d frames, %.2fs, %d bytes, %.0f ms%s)", job.uid,
                         "partial" if partial_clip else "complete", getattr(result, "backend", "?"),
                         getattr(result, "frames", len(frames)), getattr(result, "duration", 0.0),
                         getattr(result, "size", 0), (self.monotonic() - started) * 1000,
                         f", {result.corrupt} corrupt frames skipped" if getattr(result, "corrupt", 0) else "")
        except BufferError as e:
            # No disk room for the clip: retried a bounded number of times, then the
            # recording fails terminally (the alert itself is unaffected).
            attempts = int(state["attempts"].get("encode", 1))
            terminal = attempts > self.budget_retries
            log.error("event %s: %s%s", job.uid, short(e), ", giving up" if terminal else "")
            self.buffer.complete(job, error=f"budget: {short(e)}",
                                 retry_at=None if terminal else self.clock() + 60 * attempts)
        except Exception as e:
            self.stats["encode_failures"] += 1
            terminal = not job.frames() or state["attempts"]["encode"] > self.encode_retries
            log.error("event %s: encoding failed (%s)%s", job.uid, short(e), ", giving up" if terminal else "")
            self.buffer.complete(job, error=f"encode: {short(e)}",
                                 retry_at=None if terminal else self.clock() + self.encode_backoff_s)
        finally:
            if claimed:
                self.buffer.unclaim(claimed)
            tmp.unlink(missing_ok=True)

    # --- health -------------------------------------------------------------------------------

    def metrics(self) -> dict:
        with self._cv:
            waiting = sum(map(len, self._waiting.values()))
            queue = dict(queued_items=len(self._queue) + len(self._alerts) + waiting, queued_alerts=len(self._alerts),
                         pending_sessions=len(self._pending), queued_frames=self._queued_frames,
                         queued_bytes=self._queued_bytes, open_windows=len(self._windows))
        return dict(**queue, **self.stats, seals=dict(self.seals), encoder=self.encode_queue.metrics())


# --- media helpers ---------------------------------------------------------------------

def boxes_of(objs):
    """Pixel boxes recorded with a frame; None means the frame was not analysed."""
    if objs is None:
        return None
    return [[float(o.x1), float(o.y1), float(o.x2), float(o.y2)] for o in objs]


def raw_jpeg(image, quality=FRAME_QUALITY):
    if image is None:
        return None
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpg.tobytes() if ok else None


def snapshot_jpeg(frame: Frame, obj: Obj, ref=None) -> bytes:
    """JPEG (quality 85) of the best frame with its box drawn, within the API limit.
    The image comes from the frame itself or, decoded here, from its JPEG reference."""
    if frame.image is not None:
        image = frame.image.copy()
    else:
        ref = ref if ref is not None else frame.jpeg
        if ref is None:
            raise ValueError("best frame no longer available")
        image = cv2.imdecode(np.frombuffer(ref.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("best frame could not be decoded")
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


def frame_size(frame: Frame):
    if frame.meta is not None:
        return frame.meta.size
    if frame.image is not None:
        h, w = frame.image.shape[:2]
        return (w, h)
    return None


def iso(ts: float | None) -> str:
    moment = datetime.fromtimestamp(ts, timezone.utc) if ts is not None else datetime.now(timezone.utc)
    return moment.isoformat()


def clamp(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def normalised_bbox(obj: Obj, size) -> dict | None:
    """Pixels -> 0..1 of the frame, top-left origin, as x/y/w/h."""
    if size is None:
        return None
    w, h = size
    x1, y1 = clamp(obj.x1 / w), clamp(obj.y1 / h)
    x2, y2 = clamp(obj.x2 / w), clamp(obj.y2 / h)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
