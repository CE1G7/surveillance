"""3C / P1-12 / P0-06 / P1-10: Multicam D5 / QR-02 inference scheduler tests on CPU."""
import threading
import time

import pytest

from conftest import FakeClock, make_image
from config import parse_config
from framebuffer import FrameBuffer
from inference import Profile
from scheduler import InferenceScheduler, Policy
from supervisor import CameraSupervisor
from tracking import Detections
from worker import Worker, default_runtime
from zones import validate_zones

FULL_ZONE = validate_zones([{"id": "z1", "name": "Full", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
BOX = [10.0, 8.0, 30.0, 40.0]


class FakeBatchDetector:
    """Returns a person box iff image pixel [0,0,0] >= 100. Tracks real batch sizes."""

    def __init__(self, batch_max=4):
        self.profile = Profile.dynamic(1, min(2, batch_max), batch_max)
        self.batches = []

    def predict_batch(self, images):
        self.batches.append(len(images))
        out = []
        for im in images:
            val = int(im[0, 0, 0])
            if val >= 100:
                out.append(Detections([BOX], [0.9], [0]))
            else:
                out.append(Detections([], [], []))
        return out


class RecordingEM:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def confirm(self, camera_id, framebuffer, detections, zone_id=None, config_version=None):
        with self.lock:
            self.events.append((camera_id, [f.id for f in detections], zone_id))
            return len(self.events) - 1

    def extend(self, session, frame):
        pass

    def finish(self, session):
        pass


def make_cam(cid, kind, mono, det, em, *, min_frames=3):
    fb = FrameBuffer(15, 30, camera_id=cid, monotonic=mono)
    zones = () if kind == "drone" else FULL_ZONE
    rt = default_runtime(cid, kind=kind, min_frames=min_frames, zones=zones)
    w = Worker(em, cid, recognizer=det, framebuffer=fb, runtime=rt, monotonic=mono, external_inference=True)
    return fb, w


def test_never_waits_for_slow_source_and_never_revotes_same_frame():
    mono = FakeClock(100.0)
    det = FakeBatchDetector(batch_max=4)
    em = RecordingEM()
    fb_drone, w_drone = make_cam(7, "drone", mono, det, em)
    fb_slow, w_slow = make_cam(1, "fixed", mono, det, em)  # never receives frames

    sched = InferenceScheduler(det, policy=Policy(drone_fps=12.0, fixed_base_fps=2.0), monotonic=mono, async_post=False)
    sched.register(w_drone)
    sched.register(w_slow)

    # Push 1 frame on drone, tick twice without a new frame -> analysed once, never repeated
    fb_drone.set_frame(make_image(110))
    assert sched.step_once(mono()) == 1
    mono.advance(0.1)
    assert sched.step_once(mono()) == 0  # slow source empty & drone has no new frame
    assert w_drone.stats["analysed"] == 1 and w_slow.stats["analysed"] == 0

    # Push 5 fresh drone frames while fixed stays dead -> drone progresses unimpeded
    for i in range(5):
        mono.advance(0.084)
        fb_drone.set_frame(make_image(110 + i))
        assert sched.step_once(mono()) == 1
    assert w_drone.stats["analysed"] == 6 and w_slow.stats["analysed"] == 0
    assert len(em.events) == 1 and em.events[0][0] == 7


def test_d5_prioritizes_drone_guarantees_fixed_floor_and_bursts_on_candidate():
    mono = FakeClock(100.0)
    det = FakeBatchDetector(batch_max=1)  # single-slot batch forces strict priority decisions
    em = RecordingEM()
    fb_drone, w_drone = make_cam(7, "drone", mono, det, em, min_frames=3)
    fb_fixed, w_fixed = make_cam(1, "fixed", mono, det, em, min_frames=3)

    policy = Policy(drone_fps=12.0, fixed_base_fps=2.0, fixed_min_fps=1.0, fixed_burst_fps=6.0)
    sched = InferenceScheduler(det, policy=policy, max_batch=1, monotonic=mono, async_post=False)
    sched.register(w_drone)
    sched.register(w_fixed)

    # Simulate 2.5 seconds at 15 Hz ticks; fixed camera sees a person starting at t=1.0s
    burst_observed = False
    first_fixed_hit_t = None
    confirm_t = None
    for step in range(38):
        t = mono()
        fb_drone.set_frame(make_image(10))  # empty drone active continuously
        has_person = (t >= 101.0)
        fb_fixed.set_frame(make_image(150 if has_person else 10))
        sched.step_once(t)
        if w_fixed.has_active_candidate:
            burst_observed = True
            if first_fixed_hit_t is None:
                first_fixed_hit_t = t
        if confirm_t is None and any(e[0] == 1 for e in em.events):
            confirm_t = t
        mono.advance(1.0 / 15.0)

    # Drone got >= 12 fps share, fixed got >= 1 fps floor and burst-confirmed quickly (QR-02)
    assert w_drone.stats["analysed"] >= 20
    assert w_fixed.stats["analysed"] >= 4
    assert burst_observed
    assert confirm_t is not None and (confirm_t - first_fixed_hit_t) < 1.0


def test_drone_inactive_redistributes_capacity_to_fixed_cameras():
    mono = FakeClock(100.0)
    det = FakeBatchDetector(batch_max=4)
    em = RecordingEM()
    fb_drone, w_drone = make_cam(7, "drone", mono, det, em)
    fb_f1, w_f1 = make_cam(1, "fixed", mono, det, em)
    fb_f2, w_f2 = make_cam(2, "fixed", mono, det, em)

    policy = Policy(drone_fps=12.0, fixed_base_fps=2.0, fixed_idle_fps=8.0, drone_active_window_s=2.0)
    sched = InferenceScheduler(det, policy=policy, monotonic=mono, async_post=False)
    sched.register(w_drone)
    sched.register(w_f1)
    sched.register(w_f2)

    # Drone has NO frames -> inactive -> fixed cameras should run at redistributed ~8 fps (>> 2 fps)
    for _ in range(20):
        t = mono()
        fb_f1.set_frame(make_image(10))
        fb_f2.set_frame(make_image(10))
        sched.step_once(t)
        mono.advance(0.1)  # 10 Hz for 2.0 s

    assert w_f1.stats["analysed"] >= 12 and w_f2.stats["analysed"] >= 12
    assert any(b == 2 for b in det.batches)  # batched together cleanly


def test_stale_age_and_stale_epoch_frames_are_discarded_and_counted():
    mono = FakeClock(100.0)
    det = FakeBatchDetector(batch_max=4)
    em = RecordingEM()
    fb, w = make_cam(7, "drone", mono, det, em)
    sched = InferenceScheduler(det, policy=Policy(drone_max_age_s=1.0), monotonic=mono, async_post=False)
    sched.register(w)

    # 1) Frame captured at t=100, scheduler runs at t=102 -> too old, discarded before GPU
    fb.set_frame(make_image(150))
    mono.advance(2.0)
    assert sched.step_once(mono()) == 0
    assert sched.metrics()["cameras"][7]["discarded_stale_age"] == 1
    assert det.batches == []

    # 2) Epoch changes during GPU inference -> discarded at post-delivery
    fb.set_frame(make_image(150))
    orig_pred = det.predict_batch

    def pred_with_reconnect(imgs):
        fb.new_epoch()
        return orig_pred(imgs)

    det.predict_batch = pred_with_reconnect
    assert sched.step_once(mono()) == 1
    assert w.stats["analysed"] == 0
    assert sched.metrics()["cameras"][7]["discarded_stale_epoch"] == 1


def test_off_gpu_post_queue_isolates_slow_gmc_and_bounds_queue():
    det = FakeBatchDetector(batch_max=4)
    em = RecordingEM()
    mono = time.monotonic
    fb_slow, w_slow = make_cam(7, "drone", mono, det, em)
    fb_fast, w_fast = make_cam(1, "fixed", mono, det, em)

    entered = threading.Event()
    release = threading.Event()
    orig_consume = w_slow.consume_detections

    def slow_consume(frame, res):
        entered.set()
        release.wait(timeout=3.0)
        return orig_consume(frame, res)

    w_slow.consume_detections = slow_consume
    sched = InferenceScheduler(det, policy=Policy(drone_fps=60.0, fixed_base_fps=60.0, fixed_burst_fps=60.0, post_queue_size=2), async_post=True)
    sched.register(w_slow)
    sched.register(w_fast)
    try:
        # Push frames repeatedly; w_slow blocks inside post-inference while w_fast keeps completing
        for i in range(6):
            fb_slow.set_frame(make_image(10))
            fb_fast.set_frame(make_image(10))
            sched.step_once()
            time.sleep(0.025)
        assert entered.wait(2.0)
        # Fast camera completed without waiting for slow drone GMC!
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and w_fast.stats["analysed"] < 4:
            time.sleep(0.01)
        assert w_fast.stats["analysed"] >= 4
        # Bounded queue dropped oldest overflow entries on slow camera
        assert sched.metrics()["cameras"][7]["discarded_queue_full"] >= 1
    finally:
        release.set()
        assert sched.stop(timeout=3.0)


def test_supervisor_registers_and_unregisters_workers_with_scheduler():
    mono = FakeClock(100.0)
    det = FakeBatchDetector(batch_max=4)
    em = RecordingEM()
    sched = InferenceScheduler(det, monotonic=mono, async_post=False)

    def factory(runtime, source):
        fb = FrameBuffer(camera_id=runtime.camera.id, monotonic=mono)
        return Worker(em, runtime.camera.id, framebuffer=fb, recognizer=det, runtime=runtime,
                      monotonic=mono, external_inference=True)

    sup = CameraSupervisor(factory, None, serve_fixed=True, scheduler=sched)
    cfg = parse_config({
        "version": 1,
        "cameras": [
            {"id": 1, "name": "Fixed", "kind": "fixed", "area_id": 1, "enabled": True,
             "rtsp_url": "rtsp://cam/1", "stream_path": "camera-1",
             "zones": [{"id": "z1", "name": "Z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]},
            {"id": 7, "name": "Drone", "kind": "drone", "area_id": 1, "enabled": True,
             "rtsp_url": None, "stream_path": "camera-7", "zones": []},
        ],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3},
        "retention_days": 90,
    })
    assert sup.apply(cfg)
    assert sched.camera_ids() == [1, 7]
    assert sup.stop_all(timeout=2.0)
    assert sched.camera_ids() == []
