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


def test_p0_a01_fixed_camera_never_starves_on_first_turn_and_zero_dispatch_marks_degraded():
    """P0-A01: With batch_max=1, drone target 12 fps and 10 execs/s capacity over 5 s,
    a fixed camera that has NEVER been dispatched yet must still get >= 1 fps floor."""
    mono = FakeClock(10.0)
    em = RecordingEM()
    det = FakeBatchDetector(batch_max=1)
    sched = InferenceScheduler(
        det,
        policy=Policy(drone_fps=12.0, fixed_base_fps=2.0, fixed_min_fps=1.0, fixed_burst_fps=6.0),
        max_batch=1,
        monotonic=mono,
        async_post=False,
    )
    fb_d, drone = make_cam(1, "drone", mono, det, em)
    fb_f, fixed = make_cam(2, "fixed", mono, det, em)
    sched.register(drone)
    sched.register(fixed)

    # Simulate 5 seconds at 10 execs/s (1 step every 0.1 s), both cams have fresh frames every tick
    for i in range(50):
        fb_d.set_frame(make_image(30 + (i % 50)))
        fb_f.set_frame(make_image(60 + (i % 50)))
        sched.step_once(mono())
        mono.advance(0.1)

    m = sched.metrics()
    assert m["cameras"][2]["dispatched"] >= 5, f"fixed camera starved: {m['cameras'][2]}"
    assert m["cameras"][1]["dispatched"] >= 35

    # Verify zero-dispatch degradation detection: if an active fixed camera gets 0 dispatches for > 1 s,
    # both degraded and overloaded must flip True immediately.
    mono2 = FakeClock(100.0)
    sched2 = InferenceScheduler(det, policy=Policy(fixed_min_fps=1.0), monotonic=mono2, async_post=False)
    fb_f2, fixed2 = make_cam(3, "fixed", mono2, det, em)
    sched2.register(fixed2)
    fb_f2.set_frame(make_image(40))
    sched2._update_targets(list(sched2._slots.values()), mono2())
    mono2.advance(1.5)
    m2 = sched2.metrics()
    assert m2["cameras"][3]["dispatched"] == 0
    assert m2["cameras"][3]["degraded"] is True
    assert m2["overloaded"] is True


def test_p0_a02_slow_tracker_holding_worker_lock_never_blocks_scheduler_or_other_cameras():
    """P0-A02: Blocking a camera's REAL tracker.update() (which holds worker._lock) must NOT
    stall InferenceScheduler.step_once() or prevent other cameras from being scheduled."""
    entered = threading.Event()
    release = threading.Event()
    em = RecordingEM()
    det = FakeBatchDetector(batch_max=2)

    class BlockingTracker:
        epoch = 0
        stats = {}
        def accepts(self, e, fid): return True
        def update(self, *a, **k):
            entered.set()
            release.wait(timeout=5.0)
            return None

    fb1 = FrameBuffer(camera_id=1)
    fb2 = FrameBuffer(camera_id=2)
    w1 = Worker(em, 1, framebuffer=fb1, recognizer=det, tracker=BlockingTracker(),
                runtime=default_runtime(1, kind="drone", min_frames=1), external_inference=True)
    w2 = Worker(em, 2, framebuffer=fb2, recognizer=det,
                runtime=default_runtime(2, kind="fixed", min_frames=1, zones=FULL_ZONE), external_inference=True)
    sched = InferenceScheduler(det, async_post=True)
    sched.register(w1)
    sched.register(w2)
    try:
        fb1.set_frame(make_image(40))
        assert sched.step_once() == 1
        assert entered.wait(timeout=2.0)  # w1's post thread now holds w1._lock inside tracker.update()!

        # Present a fresh frame on camera 2 and run step_once() while w1._lock is STILL held
        fb2.set_frame(make_image(80))
        t0 = time.monotonic()
        ran = sched.step_once()
        dt = time.monotonic() - t0
        assert ran == 1
        assert dt < 0.15  # zero blocking on w1._lock!
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and w2.stats["analysed"] < 1:
            time.sleep(0.01)
        assert w2.stats["analysed"] >= 1
    finally:
        release.set()
        sched.stop(timeout=2.0)


def test_p0_06_burst_pulls_fixed_deadline_forward_immediately():
    """P0-06: On first candidate hit at 1 fps basal, fixed camera deadline immediately pulls forward
    to fixed_burst_fps (6 fps) so 3-of-5 confirms well under 0.6 s instead of 1.17 s."""
    mono = FakeClock(50.0)
    em = RecordingEM()
    det = FakeBatchDetector(batch_max=2)
    sched = InferenceScheduler(
        det,
        policy=Policy(drone_fps=12.0, fixed_base_fps=1.0, fixed_min_fps=1.0, fixed_burst_fps=6.0),
        monotonic=mono,
        async_post=False,
    )
    fb_d, drone = make_cam(7, "drone", mono, det, em)
    fb_f, fixed = make_cam(1, "fixed", mono, det, em, min_frames=3)
    sched.register(drone)
    sched.register(fixed)

    # First hit at t=50.0 (pixel >= 100 triggers detection in FakeBatchDetector)
    t_first = mono()
    fb_d.set_frame(make_image(10))
    fb_f.set_frame(make_image(150))
    sched.step_once(mono())
    assert fixed.has_active_candidate is True

    confirmed_at = None
    for _ in range(30):
        mono.advance(0.05)
        fb_d.set_frame(make_image(10))
        fb_f.set_frame(make_image(150))
        sched.step_once(mono())
        if em.events and confirmed_at is None:
            confirmed_at = mono()
            break
    assert confirmed_at is not None
    assert (confirmed_at - t_first) < 0.6


def test_p1_a06_consecutive_gpu_errors_propagate_to_worker_heartbeat_and_recover():
    """P1-A06: Consecutive predict_batch errors mark scheduler & worker unhealthy, turn
    heartbeat streaming=False and degraded=True, and reset cleanly upon recovery."""
    from heartbeat import Heartbeat

    mono = FakeClock(10.0)
    em = RecordingEM()
    fail_mode = {"fail": True}

    class FlakyDet(FakeBatchDetector):
        def predict_batch(self, imgs):
            if fail_mode["fail"]:
                raise RuntimeError("CUDA error")
            return super().predict_batch(imgs)

    det = FlakyDet(batch_max=2)
    sched = InferenceScheduler(det, monotonic=mono, async_post=False, max_consecutive_errors=5)
    fb, w = make_cam(1, "fixed", mono, det, em)
    sched.register(w)
    hb = Heartbeat(None, {1: fb}, scheduler=sched, monotonic=mono)
    hb.workers = {1: w}

    for i in range(6):
        fb.set_frame(make_image(20 + i))
        sched.step_once(mono())
        mono.advance(0.6)

    assert sched.consumer_healthy is False
    assert w.healthy is False
    assert hb.degraded is True
    assert hb.camera_status() == [{"camera_id": 1, "streaming": False}]
    details = hb.health_details()
    assert details["consumer_healthy"] is False and details["consecutive_gpu_errors"] >= 5

    # Recover -> counters reset and streaming returns True
    fail_mode["fail"] = False
    fb.set_frame(make_image(99))
    sched.step_once(mono())
    assert sched.consecutive_gpu_errors == 0
    assert sched.consumer_healthy is True
    assert w.healthy is True
    assert hb.camera_status() == [{"camera_id": 1, "streaming": True}]


def test_p1_a07_result_expiring_during_tracking_is_discarded_before_alert():
    """P1-A07: If tracking takes longer than fixed_max_age_s, consume_detections discards the
    stale result right before episode admission (zero alerts confirmed)."""
    from data import Obj
    from tracking import Tracked, TrackResult

    mono = FakeClock(100.0)
    em = RecordingEM()
    det = FakeBatchDetector(batch_max=1)

    class SlowClockTracker:
        epoch = 0
        stats = {}
        def accepts(self, e, fid): return True
        def update(self, cid, epoch, fid, now, dets, img, size):
            mono.advance(5.0)  # exceeds fixed_max_age_s=2.5 during tracking!
            tr = Tracked((0, 1), 0, Obj(10, 10, 40, 40, 0, 0.9), True)
            return TrackResult(cid, epoch, fid, 0, [tr])

    fb = FrameBuffer(camera_id=1, monotonic=mono)
    w = Worker(em, 1, framebuffer=fb, recognizer=det, tracker=SlowClockTracker(),
               runtime=default_runtime(1, kind="fixed", min_frames=1, zones=FULL_ZONE),
               monotonic=mono, external_inference=True)
    sched = InferenceScheduler(det, policy=Policy(fixed_max_age_s=2.5), monotonic=mono, async_post=False)
    sched.register(w)
    fb.set_frame(make_image(150))
    sched.step_once(mono())
    assert em.events == []
    assert w.stats["stale_results"] == 1


def test_p1_a06_health_details_and_analysed_fps_never_block_on_tracker_lock():
    """P1-A06: Heartbeat.health_details() and worker.analysed_fps must not block when a
    slow tracker holds worker._lock."""
    from heartbeat import Heartbeat

    entered = threading.Event()
    release = threading.Event()
    em = RecordingEM()
    det = FakeBatchDetector(batch_max=1)

    class HoldLockTracker:
        epoch = 0
        stats = {}
        def accepts(self, e, fid): return True
        def update(self, *a, **k):
            entered.set()
            release.wait(timeout=5.0)
            return None

    fb = FrameBuffer(camera_id=1)
    w = Worker(em, 1, framebuffer=fb, recognizer=det, tracker=HoldLockTracker(),
               runtime=default_runtime(1, kind="fixed", min_frames=1, zones=FULL_ZONE),
               external_inference=True)
    sched = InferenceScheduler(det, async_post=True)
    sched.register(w)
    hb = Heartbeat(None, {1: fb}, scheduler=sched)
    hb.workers = {1: w}
    try:
        fb.set_frame(make_image(150))
        sched.step_once()
        assert entered.wait(timeout=2.0)

        t0 = time.monotonic()
        details = hb.health_details()
        fps = w.analysed_fps
        dt = time.monotonic() - t0
        assert dt < 0.15
        assert "1" in details["cameras"] and fps >= 0.0
    finally:
        release.set()
        sched.stop(timeout=2.0)


def test_p1_a07_deadline_checked_at_eventmanager_admission_under_cv(tmp_path):
    """P1-A07: If deadline expires while waiting on EventManager._cv, admission rejects
    the stale alert atomically without enqueuing it."""
    from eventbuffer import EventBuffer
    from eventemitter import EdgeApi
    from EventManager import EventManager
    from heartbeat import Heartbeat

    eb = EventBuffer(tmp_path / "ev")
    hb = Heartbeat(EdgeApi("http://offline.local", "k"), {}, interval_s=30)
    em = EventManager(eb, hb, post_empty_s=0.05, result_wait_s=0.05)

    fb = FrameBuffer(camera_id=1)
    det = FakeBatchDetector(batch_max=1)
    w = Worker(em, 1, framebuffer=fb, recognizer=det,
               runtime=default_runtime(1, kind="fixed", min_frames=1, zones=FULL_ZONE),
               external_inference=True)
    fb.set_frame(make_image(150))
    frame = fb.get_frame(timeout=0)

    # Hold EventManager._cv for 180 ms while consume_detections has a 100 ms deadline
    held = threading.Event()

    def hold_cv():
        with em._cv:
            held.set()
            time.sleep(0.18)

    th = threading.Thread(target=hold_cv, daemon=True)
    th.start()
    assert held.wait(timeout=1.0)
    dl = time.monotonic() + 0.10
    w.consume_detections(frame, Detections([BOX], [0.9], [0]), deadline=dl)
    th.join(timeout=2.0)

    assert w.stats["alerts"] == 0
    assert w.stats["stale_results"] >= 1
    assert eb.ids() == []

    # Round-3 P1 fix: episode rejected due to deadline expiry must NOT stay silenced;
    # the next fresh detection of the same person must confirm 1 alert!
    em.start()
    try:
        fb.set_frame(make_image(150))
        fresh_frame = fb.get_frame(timeout=0)
        w.consume_detections(fresh_frame, Detections([BOX], [0.9], [0]), deadline=time.monotonic() + 5.0)
        assert w.stats["alerts"] == 1
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not eb.ids():
            time.sleep(0.02)
        assert len(eb.ids()) == 1
    finally:
        em.stop(timeout=2.0)

    # Queue-full rejection where deadline ALSO passes during wait must stay refused (NOT deferred_deadline!)
    class QueueFullLateEM:
        def confirm(self, cid, fb, frames, *, admit=None, admit_lock=None, **kw):
            assert admit is not None and admit() is True
            time.sleep(0.05)
            return None  # refused by queue limit, NOT by admit()!
        def extend(self, *a): pass
        def finish(self, *a): pass

    fb2 = FrameBuffer(camera_id=2)
    w2 = Worker(QueueFullLateEM(), 2, framebuffer=fb2, recognizer=det,
                runtime=default_runtime(2, kind="fixed", min_frames=1, zones=FULL_ZONE),
                external_inference=True)
    fb2.set_frame(make_image(150))
    w2.consume_detections(fb2.get_frame(timeout=0), Detections([BOX], [0.9], [0]),
                          deadline=time.monotonic() + 0.02)
    assert w2.stats["refused"] == 1
    assert w2.stats["stale_results"] == 0
    ep2 = next(iter(w2.machine.episodes.values()))
    assert ep2.notified is True and ep2.reason != "deferred_deadline"


def test_idle_scheduler_avoids_busy_spin_wakes_on_frame_and_detaches_listeners():
    """Idle scheduler must not spin at 500 Hz when cameras have no frames, yet must wake
    immediately (< 60 ms, well below idle_wait_s=0.2) when a fresh frame arrives."""
    det = FakeBatchDetector(batch_max=2)
    em = RecordingEM()
    fb, w = make_cam(2, "drone", time.monotonic, det, em)
    sched = InferenceScheduler(det, policy=Policy(drone_fps=12.0), async_post=False)
    sched.register(w)
    assert len(fb._frame_listeners) == 1
    sched.start()
    try:
        # Let it sit completely idle for 0.35 s: before the fix this spun ~175 empty polls.
        time.sleep(0.35)
        idle_polls = sched.stats["empty_polls"]
        assert idle_polls <= 6, f"scheduler busy-spun while idle ({idle_polls} empty_polls in 0.35s)"

        # Push one frame and verify near-instant wakeup via FrameBuffer listener (<< 0.2 s idle wait).
        t0 = time.monotonic()
        fb.set_frame(make_image(150))
        deadline = t0 + 0.5
        while time.monotonic() < deadline and sched.stats["batches"] < 1:
            time.sleep(0.002)
        wake_s = time.monotonic() - t0
        assert sched.stats["batches"] == 1
        assert wake_s < 0.08, f"slow wakeup after frame arrival: {wake_s:.3f}s"

        # Future-due camera must never be delayed by an idle due-empty sibling.
        fb_f, w_f = make_cam(1, "fixed", time.monotonic, det, em)
        sched.register(w_f)
        now = time.monotonic()
        with sched._lock:
            sched._slots[2].next_due = now - 1.0  # due-but-empty
            sched._slots[1].next_due = now + 0.03  # due in 30 ms
        delay, waiting = sched._next_wait_plan(now)
        assert waiting == {2}
        assert 0.02 <= delay <= 0.035

        # Unregistering detaches the listener cleanly.
        assert sched.unregister(1, timeout=1.0)
        assert fb_f._frame_listeners == []
    finally:
        assert sched.stop(timeout=2.0)
    assert fb._frame_listeners == []


def test_deadline_crossed_during_poll_does_not_park_a_ready_frame(monkeypatch):
    mono = FakeClock(10.0)
    det = FakeBatchDetector()
    fb, worker = make_cam(2, "drone", mono, det, RecordingEM())
    sched = InferenceScheduler(det, monotonic=mono, async_post=False)
    sched.register(worker)
    fb.set_frame(make_image())
    sched._slots[2].next_due = mono() + 0.01
    step = sched.step_once

    def poll(now):
        count = step(now)
        mono.advance(0.02)  # the frame was already buffered, no new callback will arrive
        if count:
            sched._stop.set()
        return count

    waits = []

    def park(timeout):
        waits.append(timeout)
        sched._stop.set()

    monkeypatch.setattr(sched, "step_once", poll)
    monkeypatch.setattr(sched._wake, "wait", park)
    sched._run()
    assert not waits
    assert det.batches == [1]


def test_detached_callback_cannot_recreate_or_wake_another_registration():
    det = FakeBatchDetector()
    sched = InferenceScheduler(det, async_post=False)
    fb, worker = make_cam(2, "drone", time.monotonic, det, RecordingEM())
    sched.register(worker)
    late = fb._frame_listeners[0]  # set_frame copied this before unregister
    assert sched.unregister(2)
    late()
    assert not sched._cam_frame_seq
    other, replacement = make_cam(2, "drone", time.monotonic, det, RecordingEM())
    sched.register(replacement)
    late()
    assert sched._cam_frame_seq == {2: 0}
    other.set_frame(make_image())
    assert sched._cam_frame_seq == {2: 1}
    assert sched.stop()


def test_stop_during_listener_attachment_does_not_leave_a_live_slot(monkeypatch):
    det = FakeBatchDetector()
    sched = InferenceScheduler(det, async_post=False)
    fb, worker = make_cam(2, "drone", time.monotonic, det, RecordingEM())
    attach = fb.add_frame_listener

    def attach_then_stop(callback):
        attach(callback)
        assert sched.stop()

    monkeypatch.setattr(fb, "add_frame_listener", attach_then_stop)
    sched.register(worker)
    assert sched.camera_ids() == []
    assert worker._scheduler is None
    assert fb._frame_listeners == []


def test_metrics_during_new_batch_use_one_sample_window(monkeypatch):
    mono = FakeClock(10.0)
    det = FakeBatchDetector()
    sched = InferenceScheduler(det, monotonic=mono, async_post=False)
    fb, worker = make_cam(2, "drone", mono, det, RecordingEM())
    sched.register(worker)
    fb.set_frame(make_image())
    assert sched.step_once() == 1
    before = sched.metrics()
    slot = sched._slots[2]
    metrics = slot.metrics

    def complete_next_batch(*args, **kwargs):
        mono.advance(0.1)
        fb.set_frame(make_image())
        assert sched.step_once() == 1
        return metrics(*args, **kwargs)

    monkeypatch.setattr(slot, "metrics", complete_next_batch)
    during = sched.metrics()
    assert sched.stats["batches"] == 2
    for key in ("batches", "frames_scheduled", "avg_batch", "batch_p50_ms", "batch_p95_ms"):
        assert during[key] == before[key]
