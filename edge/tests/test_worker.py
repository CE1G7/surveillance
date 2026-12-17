import queue
import threading

from conftest import make_image
from data import Camera, Frame
from detection_config import AppliedConfig, DetectionSettings
from worker import MAX_FRAMES_WITHOUT_PERSON, MAX_STALE_TIMEOUTS, Worker

PERSON, EMPTY, TIMEOUT = "person", "empty", "timeout"


class FakeBox:
    def __init__(self, cls):
        self.cls = [cls]
        self.conf = [0.9]
        self.xyxy = [FakeTensor([1.0, 2.0, 3.0, 4.0])]
        self.xyxyn = [FakeTensor([0.1, 0.2, 0.3, 0.4])]


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class ScriptedRecognizer:
    """Frame id -> result: ids in `person_ids` contain a person, the rest a car."""

    def __init__(self):
        self.person_ids = set()
        self.thresholds = []

    def recognize(self, image, *, confidence_threshold=None):
        self.thresholds.append(confidence_threshold)
        frame_id = int(image[0, 0, 0])
        cls = 0 if frame_id in self.person_ids else 2
        return [FakeResult([FakeBox(cls)])]


class ScriptedFrameBuffer:
    """Plays back a script of PERSON / EMPTY / TIMEOUT steps, then stops the worker."""

    def __init__(self, script, recognizer):
        self.steps = list(script)
        self.recognizer = recognizer
        self.worker = None
        self.next_id = 0

    def get_frame(self, timeout):
        if not self.steps:
            self.worker.stop_event.set()
            raise queue.Empty
        step = self.steps.pop(0)
        if step == TIMEOUT:
            raise queue.Empty
        frame_id = self.next_id % 256  # id is stored in the pixel value
        self.next_id += 1
        if step == PERSON:
            self.recognizer.person_ids.add(frame_id)
        return Frame(frame_id, make_image(frame_id), [])


class RecordingEventManager:
    """events: frame ids of each finished event (its clip). alerts: frame ids seen when its alert went out."""

    def __init__(self):
        self.events = []
        self.versions = []
        self.alerts = []
        self.lock = threading.Lock()

    def event_started(self, detections, camera_id, *, config):
        with self.lock:
            self.alerts.append([f.id for f in detections])
            return ("started", len(self.alerts))

    def event_finished(self, started, detections, framebuffer, *, config):
        with self.lock:
            assert started == ("started", len(self.events) + 1)  # the clip belongs to its own alert
            self.events.append([f.id for f in detections])
            self.versions.append(config.version)


class FakeRtmpServer:
    def stop(self):
        pass


def make_worker(recognizer, fb, em, get_config=None):
    worker = Worker(em, Camera(id=2, name="Drone", kind="drone", rtsp_url=None), recognizer=recognizer, framebuffer=fb, get_config=get_config)
    worker.source = FakeRtmpServer()  # never started, so the real one could not be stopped
    return worker


def run(script):
    recognizer = ScriptedRecognizer()
    fb = ScriptedFrameBuffer(script, recognizer)
    em = RecordingEventManager()
    worker = make_worker(recognizer, fb, em)
    fb.worker = worker
    worker._run()  # synchronously, on this thread
    for t in threading.enumerate():  # flush() hands off to daemon threads
        if t is not threading.current_thread() and t.daemon:
            t.join(timeout=1)
    return worker, em.events


def test_one_person_walkthrough_is_one_event():
    worker, events = run([PERSON] * 10 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2))
    assert len(events) == 1
    assert len(events[0]) == 10


def test_earlier_dropout_does_not_split_later_event():
    # Regression: stale_count was never reset, so after one dropout every
    # later event was flushed as soon as it had two frames.
    script = [TIMEOUT] * (MAX_STALE_TIMEOUTS + 1) + [PERSON] * 10 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2)
    worker, events = run(script)
    assert len(events) == 1
    assert len(events[0]) == 10


def test_earlier_empty_stretch_does_not_split_later_event():
    # Regression: steps_since_valid_detection was only reset by flush(), so
    # empty frames before the first person carried over into the event.
    script = [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 5) + [PERSON] * 10 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2)
    worker, events = run(script)
    assert len(events) == 1
    assert len(events[0]) == 10


def test_brief_gap_in_person_keeps_one_event():
    script = [PERSON] * 5 + [EMPTY] * 5 + [PERSON] * 5 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2)
    worker, events = run(script)
    assert events == [list(range(5)) + list(range(10, 15))]


def test_stream_stopping_ends_the_event():
    worker, events = run([PERSON] * 4 + [TIMEOUT] * (MAX_STALE_TIMEOUTS + 2))
    assert events == [[0, 1, 2, 3]]


def test_single_frame_detection_is_sent():
    # Regression: flush required more than one detection, so a person seen in
    # one frame was never reported and stayed pending until the next event.
    worker, events = run([PERSON] + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2))
    assert events == [[0]]


def test_stop_sends_pending_detections():
    recognizer = ScriptedRecognizer()
    em = RecordingEventManager()
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em)
    worker.process(Frame(0, make_image(0), []))  # no person: nothing pending
    recognizer.person_ids.add(1)
    worker.process(Frame(1, make_image(1), []))
    worker.thread = threading.Thread(target=lambda: None)
    worker.thread.start()

    worker.stop()

    assert em.events == [[1]]
    assert worker.detections == []


def test_worker_applies_confidence_minimum_frames_and_cooldown(monkeypatch):
    recognizer = ScriptedRecognizer()
    recognizer.person_ids.update(range(8))
    em = RecordingEventManager()
    config = AppliedConfig(5, DetectionSettings(0.95, 10, 2))
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em, lambda: config)
    worker.process(Frame(0, make_image(0), []))
    assert not worker.detections  # the recognized person scored 0.9
    assert recognizer.thresholds == [0.95]

    config = AppliedConfig(6, DetectionSettings(0.8, 10, 2))
    now = 100
    monkeypatch.setattr("worker.time.monotonic", lambda: now)
    worker.process(Frame(1, make_image(1), []))
    worker.flush(background=False)
    assert em.events == []  # below the frame minimum
    for frame_id in (2, 3):
        worker.process(Frame(frame_id, make_image(frame_id), []))
    worker.flush(background=False)

    now = 109
    for frame_id in (4, 5):
        worker.process(Frame(frame_id, make_image(frame_id), []))
    worker.flush(background=False)

    now = 110
    for frame_id in (6, 7):
        worker.process(Frame(frame_id, make_image(frame_id), []))
    worker.flush(background=False)
    assert em.events == [[2, 3], [6, 7]]
    assert em.alerts == [[2, 3], [6, 7]]  # 4-5 fell in the cooldown: no alert, no clip
    assert em.versions == [6, 6]


def test_alert_is_sent_while_the_person_is_still_in_view():
    recognizer = ScriptedRecognizer()
    recognizer.person_ids.update(range(5))
    em = RecordingEventManager()
    config = AppliedConfig(3, DetectionSettings(0.5, 0, 2))
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em, lambda: config)

    worker.process(Frame(0, make_image(0), []))
    assert em.alerts == []                       # one frame: below the minimum
    worker.process(Frame(1, make_image(1), []))
    assert em.alerts == [[0, 1]]                 # sent on the frame that reached it
    for frame_id in (2, 3, 4):
        worker.process(Frame(frame_id, make_image(frame_id), []))
    assert em.alerts == [[0, 1]] and em.events == []  # one alert per episode; no clip yet

    worker.flush(background=False)
    assert em.events == [[0, 1, 2, 3, 4]]        # the clip covers the whole episode


def test_changed_detection_settings_split_active_episode():
    recognizer = ScriptedRecognizer()
    recognizer.person_ids.update(range(3))
    em = RecordingEventManager()
    config = AppliedConfig(4, DetectionSettings(0.5, 0, 2))
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em, lambda: config)
    worker.process(Frame(0, make_image(0), []))  # too few frames under version 4
    config = AppliedConfig(5, DetectionSettings(0.7, 0, 2))
    worker.process(Frame(1, make_image(1), []))
    worker.process(Frame(2, make_image(2), []))
    worker.flush(background=False)
    assert em.events == [[1, 2]]
    assert em.versions == [5]
