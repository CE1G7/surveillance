import queue
import threading

import pytest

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
    """Records the decisions the worker hands over: one list of hit ids per alert."""

    def __init__(self):
        self.events = []
        self.finished = []
        self.lock = threading.Lock()

    def confirm(self, camera_id, framebuffer, detections):
        with self.lock:
            self.events.append([f.id for f in detections])
            return len(self.events) - 1

    def extend(self, session, frame):
        with self.lock:
            self.events[session].append(frame.id)

    def finish(self, session):
        with self.lock:
            self.finished.append(session)


class FakeRtmpServer:
    def stop(self, timeout=None):
        pass


def make_worker(recognizer, fb, em, min_frames=1):
    worker = Worker(em, camera_id=2, rtmp_url="rtmp://test", recognizer=recognizer, framebuffer=fb,
                    min_frames=min_frames)
    worker.rtmp_server = FakeRtmpServer()  # never started, so the real one could not be stopped
    return worker


def run(script, min_frames=1):
    recognizer = ScriptedRecognizer()
    fb = ScriptedFrameBuffer(script, recognizer)
    em = RecordingEventManager()
    worker = make_worker(recognizer, fb, em, min_frames)
    fb.worker = worker
    worker._run()  # synchronously, on this thread: no hand-off threads to wait for
    assert em.finished == list(range(len(em.events)))  # every alert was sealed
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


def test_single_frame_detection_is_sent_with_min_frames_1():
    # Regression: flush required more than one detection, so a person seen in
    # one frame was never reported and stayed pending until the next event.
    worker, events = run([PERSON] + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2))
    assert events == [[0]]


def test_alert_is_handed_over_at_confirmation_not_at_episode_end():
    # The alert must not wait for the episode to close (the old get_clip -> emit order).
    recognizer = ScriptedRecognizer()
    em = RecordingEventManager()
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em, min_frames=3)
    recognizer.person_ids.update({0, 1, 2, 3})
    for i in range(3):
        worker.process(Frame(i, make_image(i), []))
    assert em.events == [[0, 1, 2]] and em.finished == []
    worker.process(Frame(3, make_image(3), []))
    assert em.events == [[0, 1, 2, 3]] and worker.detections == []


@pytest.mark.parametrize("hits, expected", [(2, []), (3, [[0, 1, 2]]), (5, [[0, 1, 2, 3, 4]])])
def test_min_frames_3_confirms_only_after_three_hits(hits, expected):
    worker, events = run([PERSON] * hits + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2), min_frames=3)
    assert events == expected


def test_unconfirmed_candidates_expire_with_the_episode():
    script = ([PERSON] * 2 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2)) * 2
    worker, events = run(script, min_frames=3)
    assert events == []


def test_stop_seals_the_confirmed_episode():
    recognizer = ScriptedRecognizer()
    em = RecordingEventManager()
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em)
    worker.process(Frame(0, make_image(0), []))  # no person: nothing pending
    recognizer.person_ids.add(1)
    worker.process(Frame(1, make_image(1), []))
    worker.thread = threading.Thread(target=lambda: None)
    worker.thread.start()

    assert worker.stop(timeout=1)

    assert em.events == [[1]] and em.finished == [0]
    assert worker.detections == [] and worker.session is None


def test_stop_does_not_promote_candidates():
    recognizer = ScriptedRecognizer()
    em = RecordingEventManager()
    worker = make_worker(recognizer, ScriptedFrameBuffer([], recognizer), em, min_frames=3)
    recognizer.person_ids.update({0, 1})
    worker.process(Frame(0, make_image(0), []))
    worker.process(Frame(1, make_image(1), []))
    worker.thread = threading.Thread(target=lambda: None)
    worker.thread.start()

    assert worker.stop(timeout=1)
    assert em.events == [] and em.finished == []


def test_stop_returns_within_timeout_while_inference_is_blocked():
    # P2-04: a hung inference call does not hold up shutdown; the loop seals the
    # episode itself once the call returns.
    release, entered = threading.Event(), threading.Event()

    class HangingRecognizer(ScriptedRecognizer):
        def recognize(self, image):
            if int(image[0, 0, 0]) == 1:
                entered.set()
                release.wait(5)
            return super().recognize(image)

    recognizer = HangingRecognizer()
    recognizer.person_ids.update({0, 1})
    fb = ScriptedFrameBuffer([PERSON, PERSON], recognizer)
    em = RecordingEventManager()
    worker = make_worker(recognizer, fb, em)
    fb.worker = worker
    worker.thread.start()
    assert entered.wait(2)

    assert worker.stop(timeout=0.05) is False
    assert em.finished == []
    release.set()
    worker.thread.join(2)
    assert em.events == [[0, 1]] and em.finished == [0]


def test_event_manager_failure_does_not_stop_inference():
    class Broken(RecordingEventManager):
        def confirm(self, *args):
            raise RuntimeError("disk on fire")

    recognizer = ScriptedRecognizer()
    fb = ScriptedFrameBuffer([PERSON] * 3 + [EMPTY] * (MAX_FRAMES_WITHOUT_PERSON + 2) + [PERSON], recognizer)
    worker = make_worker(recognizer, fb, Broken())
    fb.worker = worker
    worker._run()
    assert fb.steps == []  # every scripted frame was analysed
