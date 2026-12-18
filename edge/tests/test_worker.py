"""Unit tests for Worker: paced detection -> real tracker -> zones -> episodes -> EventManager."""
import threading

import pytest

from conftest import FakeClock, make_image
from config import Detection, parse_config
from framebuffer import FrameBuffer
from tracking import Detections
from worker import DRONE_FPS, FIXED_BURST_FPS, FIXED_FPS, Worker, default_runtime, runtime_for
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
    def __init__(self, min_frames=3, runtime=None, recognizer=None, camera_id=2, em=None, target_fps=None):
        self.mono = FakeClock(100.0)
        self.fb = FrameBuffer(10, 30, camera_id=camera_id, monotonic=self.mono)
        self.recognizer = recognizer or ScriptedRecognizer()
        self.em = em or RecordingEM()
        rt = runtime or default_runtime(camera_id, min_frames=min_frames)
        self.worker = Worker(self.em, camera_id, recognizer=self.recognizer, framebuffer=self.fb,
                             runtime=rt, target_fps=target_fps, monotonic=self.mono)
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
    assert fixed.em.events == [] and fixed.worker.stats["analysed"] == 4

    class BrokenEM(RecordingEM):
        def confirm(self, *a, **k): raise RuntimeError("disk full")

    rig = Rig(min_frames=1, em=BrokenEM())
    rig.run([True] * 2 + [False] * 20 + [True] * 2)
    assert rig.worker.stats["refused"] == 2 and rig.worker.stats["analysed"] == 24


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


def test_pacing_drone_fixed_burst_and_disabled():
    mono = FakeClock(100.0)
    full_zone = validate_zones([{"id": "z", "name": "All", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}])

    # Drone default pacing
    fb_d = FrameBuffer(10, 30, camera_id=1, monotonic=mono)
    wd = Worker(RecordingEM(), 1, recognizer=ScriptedRecognizer(), framebuffer=fb_d,
                runtime=default_runtime(1, kind="drone"), monotonic=mono, poll_s=0.01)
    fb_d.set_frame(make_image(0))
    assert wd.step() == pytest.approx(1.0 / DRONE_FPS)

    # Fixed base -> burst while candidate active -> back to base after confirm
    fb_f = FrameBuffer(10, 30, camera_id=2, monotonic=mono)
    rec = ScriptedRecognizer(person_ids={1, 2, 3})
    wf = Worker(RecordingEM(), 2, recognizer=rec, framebuffer=fb_f,
                runtime=default_runtime(2, kind="fixed", min_frames=2, zones=full_zone), monotonic=mono, poll_s=0.01)
    fb_f.set_frame(make_image(0))  # no person
    assert wf.step() == pytest.approx(1.0 / FIXED_FPS)
    mono.advance(0.2)
    fb_f.set_frame(make_image(1))  # track created (unactivated)
    wf.step()
    mono.advance(0.2)
    fb_f.set_frame(make_image(2))  # track activated -> candidate opens -> burst FPS
    assert wf.step() == pytest.approx(1.0 / FIXED_BURST_FPS)
    mono.advance(0.2)
    fb_f.set_frame(make_image(3))  # second hit -> confirmed -> candidate cleared -> base FPS
    assert wf.step() == pytest.approx(1.0 / FIXED_FPS)

    # target_fps=None or 0 disables wait
    fb_0 = FrameBuffer(10, 30, camera_id=3, monotonic=mono)
    w0 = Worker(RecordingEM(), 3, recognizer=ScriptedRecognizer(), framebuffer=fb_0,
                runtime=default_runtime(3), target_fps=0, monotonic=mono, poll_s=0.01)
    fb_0.set_frame(make_image(0))
    assert w0.step() == 0.0
