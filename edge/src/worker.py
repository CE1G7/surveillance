import logging
import os
import queue
import threading

from data import Frame, Obj
from EventManager import EventManager
from framebuffer import FrameBuffer
from inference import Recognize
from streaming import RTMPServer

log = logging.getLogger(__name__)

# An episode ends after more than this many analysed frames without a person,
# or more than this many 1 s waits without any new frame.
MAX_FRAMES_WITHOUT_PERSON = 20
MAX_STALE_TIMEOUTS = 10


def default_min_frames() -> int:
    return max(1, int(os.environ.get("EDGE_MIN_FRAMES", "1")))


class Worker:
    """Inference loop of one camera. It only decides: confirmation, recording and
    delivery belong to the EventManager, so neither disk, encoder nor network can
    hold up the next frame."""

    def __init__(self, eventmanager: EventManager, camera_id: int, rtmp_url: str,
                 recognizer: Recognize | None = None, framebuffer: FrameBuffer | None = None,
                 min_frames: int | None = None):
        self.recognizer = recognizer or Recognize()
        # No second model: frames between analysed ones are recorded without boxes.
        self.framebuffer = framebuffer or FrameBuffer(camera_id=camera_id)
        self.rtmp_server = RTMPServer(self.framebuffer, rtmp_url)
        self.eventmanager = eventmanager
        self.min_frames = default_min_frames() if min_frames is None else max(1, int(min_frames))
        self.thread = threading.Thread(target=self._run, name=f"worker-{camera_id}")
        self._stop = threading.Event()
        self._episode = threading.Lock()
        self.detections = []   # unconfirmed candidate hits: metadata and boxes, never images
        self.session = None    # the confirmed episode's alert, if any
        self.steps_since_valid_detection = 0
        self.stale_count = 0
        self.camera_id = camera_id

    def start(self):
        self.thread.start()
        self.rtmp_server.start()

    def stop(self, timeout: float = 5.0) -> bool:
        """Stop within ``timeout``: a confirmed episode is sealed (its alert is
        already on disk), unconfirmed candidates are not promoted."""
        self._stop.set()
        self.rtmp_server.stop(timeout=timeout)
        self.thread.join(timeout)
        if self.thread.is_alive():
            log.warning("camera %s: inference still busy at shutdown", self.camera_id)
            return False  # the loop seals the episode itself when it returns
        self._end_episode()
        return True

    def _should_flush(self) -> bool:
        if not self.detections and self.session is None:
            return False
        return (self.steps_since_valid_detection > MAX_FRAMES_WITHOUT_PERSON
                or self.stale_count > MAX_STALE_TIMEOUTS)

    def _run(self):
        try:
            while not self._stop.is_set():
                if self._should_flush():
                    self.flush()
                try:
                    frame = self.framebuffer.get_frame(timeout=1)
                except queue.Empty:
                    self.stale_count += 1
                    continue
                self.stale_count = 0
                self.process(frame)
        finally:
            self._end_episode()

    def process(self, frame: Frame):
        objs = []
        for r in self.recognizer.recognize(frame.image) or []:
            for box in r.boxes:
                bcls = int(box.cls[0])
                if bcls == 0:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    objs.append(Obj(x1, y1, x2, y2, bcls, float(box.conf[0])))
        if objs:
            self.steps_since_valid_detection = 0
            self._hit(frame, objs)
        else:
            self.steps_since_valid_detection += 1
        # The result belongs to exactly this capture. Reported after the episode
        # decision, so a recording never sees a hit before its episode does.
        annotate = getattr(self.framebuffer, "annotate", None)
        if annotate is not None and getattr(frame, "meta", None) is not None:
            self._call(annotate, frame.meta, objs)

    def _hit(self, frame: Frame, objs):
        # No BGR image in the episode history: the evidence is the JPEG ring (P1-01).
        hit = Frame(frame.id, None, objs, frame.ts, meta=getattr(frame, "meta", None))
        with self._episode:
            if self.session is not None:
                self._call(self.eventmanager.extend, self.session, hit)
                return
            self.detections.append(hit)
            if len(self.detections) >= self.min_frames:
                candidates, self.detections = self.detections, []
                session = self._call(self.eventmanager.confirm, self.camera_id, self.framebuffer, candidates)
                self.session = _REFUSED if session is None else session

    def flush(self):
        self._end_episode()
        self.steps_since_valid_detection = 0
        self.stale_count = 0

    def _end_episode(self):
        with self._episode:
            session, self.session = self.session, None
            candidates, self.detections = self.detections, []
        if session is not None and session is not _REFUSED:
            self._call(self.eventmanager.finish, session)
        elif candidates:
            log.debug("camera %s: %d unconfirmed hits discarded", self.camera_id, len(candidates))

    def _call(self, method, *args):
        try:
            return method(*args)
        except Exception:
            log.exception("camera %s: %s failed", self.camera_id, getattr(method, "__name__", method))
            return None


_REFUSED = object()  # confirmation failed: keep the episode, do not re-alert it
