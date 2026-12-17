"""Unit tests for the single-loop D5 / QR-02 InferenceScheduler (CPU-only)."""
import threading
import time

import pytest

from conftest import FakeClock, make_image
from framebuffer import FrameBuffer
from scheduler import InferenceScheduler, Policy
from tracking import Detections
from worker import Worker, default_runtime
from zones import validate_zones

FULL_ZONE = validate_zones([{"id": "z1", "name": "Full", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
BOX = [10.0, 8.0, 30.0, 40.0]


class FakeBatchDetector:
    def __init__(self, batch_max=4):
        self.batch_max = batch_max
        self.batches = []

    def predict_batch(self, images):
        self.batches.append(len(images))
        return [Detections([BOX], [0.9], [0]) if int(im[0, 0, 0]) >= 100 else Detections([], [], []) for im in images]


class RecordingEM:
    def __init__(self):
        self.events = []

    def confirm(self, cid, fb, dets, zone_id=None, config_version=None):
        self.events.append((cid, [f.id for f in dets], zone_id))
        return len(self.events) - 1

    def extend(self, session, frame): pass
    def finish(self, session): pass


def _cam(cid, kind, mono, det, em, *, min_frames=3):
    fb = FrameBuffer(15, 30, camera_id=cid, monotonic=mono)
    zones = () if kind == "drone" else FULL_ZONE
    rt = default_runtime(cid, kind=kind, min_frames=min_frames, zones=zones)
    w = Worker(em, cid, framebuffer=fb, recognizer=det, runtime=rt, external_inference=True, monotonic=mono)
    return fb, w


def test_d5_priorities_burst_and_idle_redistribution():
    mono = FakeClock(100.0)
    det, em = FakeBatchDetector(batch_max=4), RecordingEM()
    fb_d, w_d = _cam(1, "drone", mono, det, em)
    fb_f1, w_f1 = _cam(2, "fixed", mono, det, em)
    fb_f2, w_f2 = _cam(3, "fixed", mono, det, em)
    sched = InferenceScheduler(det, policy=Policy(), monotonic=mono)
    for w in (w_d, w_f1, w_f2):
        sched.register(w)

    # Drone active + fixed 1 has person (triggers burst) + fixed 2 empty
    fb_d.set_frame(make_image(10))
    fb_f1.set_frame(make_image(150))  # person -> opens candidate -> burst_fps (6)
    fb_f2.set_frame(make_image(10))
    assert sched.step_once(mono()) == 3
    assert det.batches == [3]
    assert w_f1.has_active_candidate is True

    # Next step after 0.2s: drone (12 fps) and bursting fixed 1 (6 fps) are due; fixed 2 (2 fps) is not
    mono.advance(0.2)
    fb_d.set_frame(make_image(10))
    fb_f1.set_frame(make_image(150))
    fb_f2.set_frame(make_image(10))
    assert sched.step_once(mono()) == 2
    m = sched.metrics()["cameras"]
    assert m[1]["target_fps"] == 12.0 and m[2]["target_fps"] == 6.0 and m[3]["target_fps"] == 2.0

    # Confirm fixed 1 on 3rd hit
    mono.advance(0.2)
    fb_f1.set_frame(make_image(150))
    assert sched.step_once(mono()) >= 1
    assert len(em.events) == 1 and em.events[0][0] == 2 and em.events[0][2] == "z1"

    # Drone goes inactive (> 3s without frames) -> fixed cameras scale up to fixed_idle_fps (10 fps)
    mono.advance(4.0)
    fb_f2.set_frame(make_image(10))
    sched.step_once(mono())
    assert sched.metrics()["cameras"][3]["target_fps"] == 10.0


def test_fixed_min_fps_floor_prevents_starvation_when_batch_is_one():
    mono = FakeClock(100.0)
    det, em = FakeBatchDetector(batch_max=1), RecordingEM()
    fb_d, w_d = _cam(1, "drone", mono, det, em)
    fb_f, w_f = _cam(2, "fixed", mono, det, em)
    sched = InferenceScheduler(det, policy=Policy(drone_fps=12.0, fixed_base_fps=2.0, fixed_min_fps=1.0), monotonic=mono)
    sched.register(w_d)
    sched.register(w_f)

    for _ in range(31):  # 3.0 seconds (t=100.0 .. 103.0) at 10 Hz ticks with batch_max=1
        fb_d.set_frame(make_image(10))
        fb_f.set_frame(make_image(10))
        sched.step_once(mono())
        mono.advance(0.1)

    m = sched.metrics()["cameras"]
    assert m[1]["dispatched"] > m[2]["dispatched"]
    assert m[2]["dispatched"] >= 3  # guaranteed >= 1 fps floor despite busy drone


def test_stale_frames_discarded_and_gpu_errors_mark_unhealthy():
    mono = FakeClock(100.0)
    calls = {"n": 0}

    class FlakyDet:
        batch_max = 2

        def predict_batch(self, imgs):
            calls["n"] += 1
            raise RuntimeError("CUDA OOM")

    det, em = FlakyDet(), RecordingEM()
    fb, w = _cam(1, "drone", mono, det, em)
    sched = InferenceScheduler(det, policy=Policy(max_frame_age_s=1.0), monotonic=mono, max_consecutive_errors=2)
    sched.register(w)

    # Frame older than max_frame_age_s is discarded before reaching GPU
    fb.set_frame(make_image(10))
    mono.advance(2.0)
    assert sched.step_once(mono()) == 0
    assert calls["n"] == 0 and sched.metrics()["cameras"][1]["discarded"] == 1

    # Consecutive GPU errors flip consumer_healthy -> False
    for _ in range(2):
        fb.set_frame(make_image(10))
        sched.step_once(mono())
        mono.advance(0.2)
    assert sched.consumer_healthy is False and sched.degraded is True


def test_scheduler_background_thread_start_stop_and_unregister():
    det, em = FakeBatchDetector(batch_max=2), RecordingEM()
    fb, w = _cam(1, "drone", time.monotonic, det, em)
    sched = InferenceScheduler(det)
    sched.register(w)
    assert sched.camera_ids() == [1]
    sched.start()
    fb.set_frame(make_image(150))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and sched.stats["batches"] == 0:
        time.sleep(0.01)
    assert sched.stats["batches"] >= 1
    assert sched.unregister(1) is True and sched.camera_ids() == []
    assert sched.stop(timeout=2.0) is True
