"""Worker loop of 1C: detector -> real tracker -> zones -> N-of-M episodes -> decisions.

Frames come from a real FrameBuffer on a fake monotonic clock, so every exit and
expiry is measured in seconds, never in frame counts (P1-12)."""
import queue
import threading

import pytest

from conftest import FakeClock, make_image
from config import Detection
from framebuffer import FrameBuffer
from tracking import Detections
from worker import Worker, default_runtime, runtime_for
from zones import validate_zones

BOX = [10.0, 8.0, 30.0, 40.0]


class ScriptedRecognizer:
    """Frame id (stored in the pixel value) -> one detection. Ids in ``person_ids``
    are a person with ``conf.get(id, 0.9)``, the rest a car. Counts calls."""

    def __init__(self, person_ids=(), conf=None, box=BOX):
        self.person_ids = set(person_ids)
        self.conf = dict(conf or {})
        self.box = box
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        frame_id = int(image[0, 0, 0])
        person = frame_id in self.person_ids
        return Detections([self.box], [self.conf.get(frame_id, 0.9)], [0 if person else 2])


class FakeRtmpServer:
    def stop(self, timeout=None):
        pass


class RecordingEventManager:
    """Records the decisions the worker hands over: one list of hit ids per alert."""

    def __init__(self):
        self.events = []
        self.meta = []
        self.finished = []
        self.lock = threading.Lock()

    def confirm(self, camera_id, framebuffer, detections, zone_id=None, config_version=None):
        with self.lock:
            self.events.append([f.id for f in detections])
            self.meta.append(dict(camera_id=camera_id, zone_id=zone_id, config_version=config_version,
                                  first_ts=detections[0].ts))
            return len(self.events) - 1

    def extend(self, session, frame):
        with self.lock:
            self.events[session].append(frame.id)

    def finish(self, session):
        with self.lock:
            self.finished.append(session)


class Rig:
    """One camera on a fake clock. ``step(person, dt)`` captures, analyses, advances."""

    def __init__(self, min_frames=3, runtime=None, recognizer=None, camera_id=2, em=None):
        self.mono = FakeClock(100.0)
        self.fb = FrameBuffer(10, 30, camera_id=camera_id, monotonic=self.mono)
        self.recognizer = recognizer or ScriptedRecognizer()
        self.em = em or RecordingEventManager()
        runtime = runtime or default_runtime(camera_id, min_frames=min_frames)
        self.worker = Worker(self.em, camera_id, recognizer=self.recognizer, framebuffer=self.fb,
                             runtime=runtime, monotonic=self.mono)
        self.n = 0

    def step(self, person=True, dt=0.2, conf=None, analyse=True):
        frame_id = self.n % 256
        self.n += 1
        (self.recognizer.person_ids.add if person else self.recognizer.person_ids.discard)(frame_id)
        if conf is not None:
            self.recognizer.conf[frame_id] = conf
        self.fb.set_frame(make_image(frame_id))
        frame = self.fb.get_frame(timeout=0)
        if analyse:
            self.worker.process(frame)
        self.mono.advance(dt)
        self.worker.tick()
        return frame

    def run(self, script, dt=0.2):
        for s in script:
            self.step(s, dt)


def test_one_person_walkthrough_is_one_event():
    rig = Rig()
    rig.run([True] * 10 + [False] * 20)  # 2 s present, 4 s absent at 5 fps
    assert rig.em.events == [list(range(10))]
    assert rig.em.finished == [0]


@pytest.mark.parametrize("hits, expected", [(1, [[0]]), (2, [[0, 1]])])
def test_min_frames_1_confirms_at_the_first_hit(hits, expected):
    rig = Rig(min_frames=1)
    rig.run([True] * hits + [False] * 20)
    assert rig.em.events == expected


@pytest.mark.parametrize("hits, expected", [(2, []), (3, [[0, 1, 2]]), (5, [[0, 1, 2, 3, 4]])])
def test_min_frames_3_confirms_only_after_three_hits(hits, expected):
    rig = Rig(min_frames=3)
    rig.run([True] * hits + [False] * 20)
    assert rig.em.events == expected


def test_alert_is_handed_over_at_confirmation_not_at_episode_end():
    rig = Rig(min_frames=3)
    rig.run([True] * 3)
    assert rig.em.events == [[0, 1, 2]] and rig.em.finished == []
    rig.step(True)
    assert rig.em.events == [[0, 1, 2, 3]] and rig.worker.machine.candidates == {}


def test_brief_gap_keeps_one_event_and_detected_at_is_the_first_hit():
    rig = Rig()
    first = rig.step(True)
    rig.run([True] * 4 + [False] * 5 + [True] * 5 + [False] * 20)  # 1 s gap < 3 s exit
    assert len(rig.em.events) == 1
    assert rig.em.events[0] == list(range(5)) + list(range(10, 15))
    assert rig.em.meta[0]["first_ts"] == first.ts


def test_interleaved_misses_confirm_n_of_m():
    rig = Rig(min_frames=3)
    rig.run([True, False, True, False, True])  # 3 of the last 5, within 2 s
    assert rig.em.events == [[0, 2, 4]]


def test_unconfirmed_candidates_expire_with_time():
    rig = Rig(min_frames=3)
    rig.run(([True] * 2 + [False] * 15) * 2)
    assert rig.em.events == []


def test_repeated_frame_is_neither_analysed_nor_counted():
    # P1-12: a frame handed twice adds no vote and no analysis.
    rig = Rig(min_frames=2)
    frame = rig.step(True)
    rig.worker.process(frame)
    rig.worker.process(frame)
    assert rig.recognizer.calls == 1
    assert rig.worker.stats["analysed"] == 1 and rig.worker.stats["repeated"] == 2
    assert rig.worker.machine.stats["steps"] == 1 and rig.em.events == []
    rig.step(True)
    assert rig.em.events == [[0, 1]]


def test_variable_cadence_and_votes_that_expire_by_time():
    # 1 fps: three hits span exactly 2 s and confirm; at 0.4 fps they never do.
    rig = Rig(min_frames=3)
    rig.run([True] * 3, dt=1.0)
    assert len(rig.em.events) == 1
    slow = Rig(min_frames=3)
    slow.run([True] * 6, dt=2.5)
    assert slow.em.events == [] and slow.worker.machine.stats["expired"] >= 1


def test_exit_fires_on_the_timer_without_new_frames():
    rig = Rig(min_frames=1)
    rig.step(True)
    assert rig.em.events == [[0]] and rig.em.finished == []
    rig.mono.advance(2.0)
    rig.worker.tick()
    assert rig.em.finished == []
    rig.mono.advance(1.0)
    rig.worker.tick()  # 3 s without valid evidence and no frame at all: stable exit
    assert rig.em.finished == [0]


def test_stream_stopping_ends_the_event():
    rig = Rig(min_frames=1)
    rig.run([True] * 4)
    for _ in range(20):  # get_frame timeouts: only the timer runs
        rig.mono.advance(0.25)
        rig.worker.tick()
    assert rig.em.events == [[0, 1, 2, 3]] and rig.em.finished == [0]


def test_stop_seals_the_confirmed_episode():
    rig = Rig(min_frames=1)
    rig.step(False)
    rig.step(True)
    assert rig.worker.stop(timeout=1)
    assert rig.em.events == [[1]] and rig.em.finished == [0]
    assert rig.worker.machine.episodes == {} and rig.worker.machine.candidates == {}


def test_stop_does_not_promote_candidates():
    rig = Rig(min_frames=3)
    rig.run([True, True])
    assert rig.worker.stop(timeout=1)
    assert rig.em.events == [] and rig.em.finished == []


def test_stop_returns_within_timeout_while_inference_is_blocked():
    # P2-04: a hung inference call does not hold up shutdown; the loop seals the
    # episode itself once the call returns.
    release, entered = threading.Event(), threading.Event()

    class Hanging(ScriptedRecognizer):
        def recognize(self, image):
            if int(image[0, 0, 0]) == 1:
                entered.set()
                release.wait(5)
            return super().recognize(image)

    class Source:
        def __init__(self):
            self.frames = []

        def get_frame(self, timeout):
            if not self.frames:
                raise queue.Empty
            return self.frames.pop(0)

    rig = Rig(min_frames=1, recognizer=Hanging({0, 1}))
    source = Source()
    for i in range(2):
        rig.fb.set_frame(make_image(i))
        source.frames.append(rig.fb.get_frame(timeout=0))
        rig.mono.advance(0.1)
    rig.worker.framebuffer = source
    rig.worker.thread.start()
    assert entered.wait(2)

    assert rig.worker.stop(timeout=0.05) is False
    assert rig.em.finished == []
    release.set()
    rig.worker.thread.join(2)
    assert rig.em.events == [[0, 1]] and rig.em.finished == [0]


def test_event_manager_failure_does_not_stop_inference():
    class Broken(RecordingEventManager):
        def confirm(self, *args, **kwargs):
            raise RuntimeError("disk on fire")

    rig = Rig(min_frames=1, em=Broken())
    rig.run([True] * 3 + [False] * 20 + [True])
    assert rig.worker.stats["analysed"] == 24 and rig.worker.stats["refused"] == 2


def test_decisions_carry_the_applied_version_and_zone():
    zones = validate_zones([{"id": "gate", "name": "Gate", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    rt = default_runtime(4, kind="fixed", min_frames=1, zones=zones, version=9)
    rig = Rig(runtime=rt, camera_id=4)
    rig.step(True)
    assert rig.em.meta == [dict(camera_id=4, zone_id="gate", config_version=9, first_ts=rig.em.meta[0]["first_ts"])]


def test_fixed_camera_without_zones_captures_but_does_not_alert():
    rig = Rig(runtime=default_runtime(4, kind="fixed", min_frames=1, zones=()), camera_id=4)
    rig.run([True] * 5)
    assert rig.em.events == [] and rig.worker.stats["analysed"] == 5
    assert rig.worker.machine.stats["suspended"] == 5
    assert rig.fb.metrics()["analysed"] == 5  # the recording still gets its boxes


def test_configuration_swaps_only_between_frames():
    # P1-08: a configuration applied while a frame is being analysed does not touch
    # that frame's decision; the next frame uses the new version, and the votes of
    # the old version are not mixed into it.
    entered, release = threading.Event(), threading.Event()

    class Slow(ScriptedRecognizer):
        def recognize(self, image):
            if int(image[0, 0, 0]) == 2:
                entered.set()
                release.wait(5)
            return super().recognize(image)

    rig = Rig(runtime=default_runtime(2, min_frames=3, version=1), recognizer=Slow())
    new = default_runtime(2, min_frames=3, version=2)
    rig.step(True)
    rig.step(True)
    t = threading.Thread(target=rig.step, args=(True,))
    t.start()
    assert entered.wait(2)
    rig.worker.apply_config(new)   # from the configuration thread, mid-frame
    release.set()
    t.join(2)
    assert [m["config_version"] for m in rig.em.meta] == [1]
    rig.run([True] * 2)            # v2 starts from zero votes: no mixed hits
    assert len(rig.em.events) == 1 and rig.worker.runtime.version == 2
    rig.run([False] * 20 + [True] * 3)
    assert [m["config_version"] for m in rig.em.meta] == [1, 2]


def test_runtime_from_the_applied_configuration():
    from config import parse_config
    raw = {"version": 5, "cameras": [{"id": 7, "name": "D", "kind": "drone", "area_id": 1, "enabled": True,
                                      "rtsp_url": None, "stream_path": "camera-7", "zones": []}],
           "detection": {"confidence_threshold": 0.6, "cooldown_seconds": 10, "min_frames": 2},
           "retention_days": 90}
    rt = runtime_for(parse_config(raw), 7)
    assert rt.version == 5 and rt.params.min_frames == 2 and rt.params.window == 5
    assert rt.params.confidence_threshold == 0.6 and rt.params.cooldown_s == 10
    assert rt.zonemap.whole_frame and not rt.params.static
    assert rt.detection == Detection(0.6, 10.0, 2)
