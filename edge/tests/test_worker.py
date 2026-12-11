import queue
import threading

from conftest import make_image
from data import Frame
from worker import MAX_FRAMES_WITHOUT_PERSON, MAX_STALE_TIMEOUTS, Worker

PERSON, EMPTY, TIMEOUT = "person", "empty", "timeout"


class FakeBox:
    def __init__(self, cls):
        self.cls = [cls]
        self.conf = [0.9]
        self.xyxy = [FakeTensor([1.0, 2.0, 3.0, 4.0])]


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

    def recognize(self, image):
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
            self.worker._stop.set()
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
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def event_detection(self, detections, framebuffer, camera_id):
        with self.lock:
            self.events.append([f.id for f in detections])


class FakeRtmpServer:
    def stop(self):
        pass


def make_worker(recognizer, fb, em):
    worker = Worker(em, camera_id=2, rtmp_url="rtmp://test", recognizer=recognizer, framebuffer=fb)
    worker.rtmp_server = FakeRtmpServer()  # never started, so the real one could not be stopped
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
