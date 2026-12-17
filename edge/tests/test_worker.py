"""Unit tests for Worker: detector -> real tracker -> zones -> episodes -> EventManager."""
import threading

import pytest

from conftest import FakeClock, make_image
from config import Detection, parse_config
from framebuffer import FrameBuffer
from tracking import Detections
from worker import Worker, default_runtime, runtime_for
from zones import validate_zones

BOX = [10.0, 8.0, 30.0, 40.0]


class ScriptedRecognizer:
    def __init__(self, person_ids=(), conf=None, box=BOX):
        self.person_ids, self.conf, self.box, self.calls = set(person_ids), dict(conf or {}), box, 0

    def recognize(self, image):
        self.calls += 1
        fid = int(image[0, 0, 0])
        return Detections([self.box], [self.conf.get(fid, 0.9)], [0 if fid in self.person_ids else 2])


class RecordingEM:
    def __init__(self):
        self.events, self.meta, self.finished = [], [], []
        self.lock = threading.Lock()

    def confirm(self, cid, fb, dets, zone_id=None, config_version=None):
        with self.lock:
            self.events.append([f.id for f in dets])
            self.meta.append(dict(camera_id=cid, zone_id=zone_id, config_version=config_version, first_ts=dets[0].ts))
            return len(self.events) - 1

    def extend(self, session, frame):
        with self.lock:
            self.events[session].append(frame.id)

    def finish(self, session):
        with self.lock:
            self.finished.append(session)


class Rig:
    def __init__(self, min_frames=3, runtime=None, recognizer=None, camera_id=2, em=None):
        self.mono = FakeClock(100.0)
        self.fb = FrameBuffer(10, 30, camera_id=camera_id, monotonic=self.mono)
        self.recognizer = recognizer or ScriptedRecognizer()
        self.em = em or RecordingEM()
        rt = runtime or default_runtime(camera_id, min_frames=min_frames)
        self.worker = Worker(self.em, camera_id, recognizer=self.recognizer, framebuffer=self.fb,
                             runtime=rt, monotonic=self.mono)
        self.n = 0

    def step(self, person=True, dt=0.2, conf=None):
        fid = self.n % 256
        self.n += 1
        (self.recognizer.person_ids.add if person else self.recognizer.person_ids.discard)(fid)
        if conf is not None:
            self.recognizer.conf[fid] = conf
        self.fb.set_frame(make_image(fid))
        frame = self.fb.get_frame(timeout=0)
        self.worker.process(frame)
        self.mono.advance(dt)
        self.worker.tick()
        return frame

    def run(self, script, dt=0.2):
        for s in script:
            self.step(s, dt)


def test_walkthrough_min_frames_and_brief_gap():
    rig = Rig(min_frames=3)
    first = rig.step(True)
    rig.run([True] * 4 + [False] * 5 + [True] * 5 + [False] * 20)
    assert rig.em.events == [list(range(5)) + list(range(10, 15))]
    assert rig.em.finished == [0] and rig.em.meta[0]["first_ts"] == first.ts

    one = Rig(min_frames=1)
    one.run([True, False] + [False] * 20)
    assert one.em.events == [[0]]


def test_repeated_frame_ignored_and_timer_exit():
    rig = Rig(min_frames=2)
    f = rig.step(True)
    rig.worker.process(f)
    assert rig.recognizer.calls == 1 and rig.worker.stats["repeated"] == 1
    rig.step(True)
    assert rig.em.events == [[0, 1]] and rig.em.finished == []
    rig.mono.advance(3.2)
    rig.worker.tick()
    assert rig.em.finished == [0]


def test_stop_seals_confirmed_and_drops_candidates():
    rig = Rig(min_frames=1)
    rig.step(True)
    assert rig.worker.stop(timeout=1) and rig.em.finished == [0]

    cand = Rig(min_frames=3)
    cand.run([True, True])
    assert cand.worker.stop(timeout=1) and cand.em.events == []


def test_fixed_without_zones_and_eventmanager_exception_resilience():
    fixed = Rig(runtime=default_runtime(4, kind="fixed", min_frames=1, zones=()), camera_id=4)
    fixed.run([True] * 4)
    assert fixed.em.events == [] and fixed.fb.metrics()["analysed"] == 4

    class BrokenEM(RecordingEM):
        def confirm(self, *a, **k): raise RuntimeError("disk full")

    rig = Rig(min_frames=1, em=BrokenEM())
    rig.run([True] * 2 + [False] * 20 + [True])
    assert rig.worker.stats["refused"] == 2 and rig.worker.stats["analysed"] == 23


def test_config_swap_between_frames_and_runtime_for():
    rig = Rig(runtime=default_runtime(2, min_frames=3, version=1))
    rig.run([True, True])
    rig.worker.apply_config(default_runtime(2, min_frames=3, version=2))
    rig.run([True, True])  # v2 cleared v1 votes
    assert rig.em.events == [] and rig.worker.runtime.version == 2
    rig.step(True)
    assert [m["config_version"] for m in rig.em.meta] == [2]

    raw = {"version": 5, "cameras": [{"id": 7, "name": "D", "kind": "drone", "area_id": 1, "enabled": True,
                                      "rtsp_url": None, "stream_path": "camera-7", "zones": []}],
           "detection": {"confidence_threshold": 0.6, "cooldown_seconds": 10, "min_frames": 2}, "retention_days": 90}
    rt = runtime_for(parse_config(raw), 7)
    assert rt.version == 5 and rt.detection == Detection(0.6, 10.0, 2) and rt.zonemap.whole_frame
