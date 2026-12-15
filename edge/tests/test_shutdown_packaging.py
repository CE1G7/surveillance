"""3D / P2-04 / P2-06: Graceful shutdown under blocked capture, encoder & HTTP upload,
offline restart reconciliation, startup publish-lock/corrupt-engine fallback, and
Docker/Compose packaging hygiene on CPU."""
import fcntl
import json
import os
import threading
import time
import uuid
from pathlib import Path

import pytest
import requests

from conftest import KEY, FakeClock, make_image
from data import Frame, Obj
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from inference import Detector, IncompatibleModel, Profile
from main import shutdown, write_health
from scheduler import InferenceScheduler
from supervisor import CameraSupervisor
from tracking import Detections
from worker import Worker, default_runtime

REPO = Path(__file__).resolve().parents[2]


class BlockedCapture:
    """Simulates an RTSP open/read hung longer than the shutdown budget."""

    def __init__(self, unblock_ev: threading.Event):
        self.unblock = unblock_ev
        self.stop_called = threading.Event()
        self.streaming = False

    def start(self):
        pass

    def stop(self, timeout=None):
        self.stop_called.set()
        return self.unblock.wait(timeout=timeout)


class SlowUploadApi(EdgeApi):
    """Simulates a blocked HTTP upload / down API during shutdown."""

    def __init__(self, unblock_ev: threading.Event):
        super().__init__("http://offline.local", KEY, timeout=5, retries=3, backoff_s=5.0)
        self.unblock = unblock_ev

    def send(self, method, path, *, timeout, **kwargs):
        if not self.unblock.wait(timeout=min(0.4, timeout)):
            raise requests.ConnectionError("API offline")
        raise requests.ConnectionError("API offline")


def test_p2_04_shutdown_bounded_under_blocked_rtsp_encoder_and_http_then_reconciles_offline(tmp_path):
    """P2-04: Stop while RTSP capture, encoder and HTTP upload are blocked -> exits within
    the single monotonic budget; on restart (still offline), persisted work is reconciled."""
    unblock_rtsp = threading.Event()
    unblock_http = threading.Event()
    enc_entered = threading.Event()
    enc_release = threading.Event()

    buf_dir = tmp_path / "events"
    eb = EventBuffer(buf_dir)
    api = SlowUploadApi(unblock_http)
    hb = Heartbeat(api, {}, interval_s=30, retry_s=30)

    # Seed one pending alert + one recording in EventManager with a slow encoder
    class _SlowEncoder:
        name = "slow-enc"

        def open(self, path, w, h, rate):
            enc_entered.set()
            enc_release.wait(timeout=5.0)
            raise RuntimeError("encoder interrupted")

    em = EventManager(eb, hb, backends=[_SlowEncoder()], post_empty_s=0.05, result_wait_s=0.05,
                      encode_backoff_s=0.05)
    em.start()
    emitter = EventEmitter(api, eb, idle_s=0.05)
    emitter.start()

    class _Det:
        profile = Profile.dynamic(1, 1, 2)

        def predict_batch(self, imgs):
            return [Detections([], [], []) for _ in imgs]

        def recognize(self, im):
            return Detections([], [], [])

    det = _Det()
    sched = InferenceScheduler(det, async_post=True)
    sched.start()

    # Two cameras whose RTSP captures are both blocked on shutdown
    caps = []

    def make_worker(cid):
        fb = FrameBuffer(camera_id=cid)
        fb.set_frame(make_image(50))
        cap = BlockedCapture(unblock_rtsp)
        caps.append(cap)
        w = Worker(em, cid, capture=cap, framebuffer=fb, recognizer=det,
                   runtime=default_runtime(cid, min_frames=1), external_inference=True)
        return w, fb

    w1, fb1 = make_worker(1)
    w2, fb2 = make_worker(2)
    sup = CameraSupervisor(lambda rt, src: None, hb, scheduler=sched)
    sup.workers = {1: w1, 2: w2}
    sup.sources = {1: ("rtsp", "fixed", "rtsp://1"), 2: ("rtsp", "fixed", "rtsp://2")}
    sched.register(w1)
    sched.register(w2)

    # Confirm one real alert on cam 1 so EventManager has a persisted alert + blocked encoder job
    frame = fb1.get_frame(timeout=0)
    hit = Frame(frame.id, frame.image, [Obj(10, 10, 40, 40, 0, 0.9)], frame.ts, meta=frame.meta, jpeg=frame.jpeg)
    fb1.annotate(frame.meta, hit.objs)
    session = em.confirm(1, fb1, [hit], zone_id="z1", config_version=1)
    assert session is not None
    em.finish(session)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (eb.ids() and enc_entered.is_set()):
        time.sleep(0.02)
    assert len(eb.ids()) == 1 and enc_entered.is_set()
    uid = eb.ids()[0]

    # Run bounded shutdown (budget = 1.2s total, well below blocked captures/encoder/HTTP!)
    t0 = time.monotonic()
    clean = shutdown(sup, em, emitter, timeout=1.2, heartbeat=hb, scheduler=sched, api=api)
    elapsed = time.monotonic() - t0

    # Parallel stop_all + single deadline keeps total elapsed strictly bounded near budget!
    assert clean is False
    assert elapsed < 2.2
    assert all(c.stop_called.is_set() for c in caps)
    assert w1.fenced and w2.fenced
    assert sched.camera_ids() == []

    # Release blocked stubs AND wait for the old process's threads to fully exit before
    # simulating the next process startup on the same EventBuffer directory (P2-A07).
    enc_release.set()
    unblock_rtsp.set()
    unblock_http.set()
    assert em.stop(timeout=3.0)
    assert emitter.stop(timeout=3.0)
    assert w1.stop(timeout=2.0) and w2.stop(timeout=2.0)

    # Next startup while API is STILL offline: EventBuffer reconciles the persisted entry
    eb2 = EventBuffer(buf_dir)
    assert eb2.ids() == [uid]
    st = eb2.state(uid)
    assert st["alert"] == "pending"  # never lost, ready to retry once API returns
    # Seal/reconcile locally with real libx264 encoder even while API stays offline
    em2 = EventManager(eb2, hb, post_empty_s=0.05, result_wait_s=0.05, encode_backoff_s=0.05)
    em2.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = eb2.state(uid)
            if cur.get("recording") in ("ready", "partial"):
                break
            time.sleep(0.05)
        final_state = eb2.state(uid)
        assert final_state["alert"] == "pending"
        assert final_state["recording"] in ("ready", "partial")
        assert final_state["upload"] == "waiting"  # awaits alert confirmation once API returns
        clip_path = buf_dir / str(uid) / "clip.mp4"
        assert clip_path.exists() and clip_path.stat().st_size > 0
        from encoder import validate_mp4
        assert validate_mp4(clip_path)["frames"] >= 1
    finally:
        assert em2.stop(timeout=3.0)


def test_p2_04_edge_api_cancel_interrupts_retry_sleep_immediately():
    api = EdgeApi("http://offline.local", KEY, timeout=1, retries=3, backoff_s=10.0)
    api.send = lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down"))

    done = threading.Event()
    t0 = time.monotonic()

    def run():
        with pytest.raises(requests.ConnectionError):
            api.request("GET", "/api/v1/edge/config")
        done.set()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.05)
    api.cancel()
    assert done.wait(timeout=1.0)
    assert time.monotonic() - t0 < 1.0


def test_p2_06_corrupt_engine_falls_back_cleanly_and_honors_publish_lock(tmp_path):
    pub = tmp_path / "published"
    eng_dir = pub / "demo_engine"
    eng_dir.mkdir(parents=True)
    engine = eng_dir / "model.engine"
    engine.write_bytes(b"corrupted-bytes")
    (eng_dir / "model.engine.json").write_text(json.dumps({
        "name": "demo_engine",
        "engine": {"sha256": "0" * 64},
        "validation": {"passed": True},
    }))
    fallback = tmp_path / "yolo26m.pt"
    fallback.write_bytes(b"pt-fallback")

    lock_path = pub / ".publish.lock"
    lock_path.write_bytes(b"")

    # Hold exclusive publish lock briefly in another fd to prove startup waits on LOCK_SH
    fd = os.open(lock_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    loaded = []

    class FakeBackend:
        format = "pt"
        names = {0: "person"}
        task = "detect"
        stride = 32
        profile = Profile.dynamic(1, 1, 1)
        declared_final = False

        def prepare(self, x):
            return x

        def __call__(self, x):
            import numpy as np
            return np.zeros((x.shape[0], 5, 8400), dtype=np.float32)

        def synchronize(self):
            pass

    def loader(path, device, half, bmax):
        loaded.append(Path(path).name)
        return FakeBackend()

    def release_later():
        time.sleep(0.15)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    threading.Thread(target=release_later, daemon=True).start()
    t0 = time.monotonic()
    det = Detector(engine, fallback=fallback, device="cpu", warmup=1, loader=loader)
    elapsed = time.monotonic() - t0

    assert elapsed >= 0.12  # waited for publish lock release before verifying manifest
    assert det.fallback is not None and det.fallback["active"] is True
    assert "corrupt" in det.fallback["reason"]
    assert loaded == ["yolo26m.pt"]


def test_health_file_atomic_write(tmp_path):
    hf = tmp_path / "health" / "edge_health.json"
    write_health(hf, {"pid": os.getpid(), "ts": 123.4, "degraded": False})
    assert json.loads(hf.read_text())["pid"] == os.getpid()
    assert not list(hf.parent.glob("*.tmp"))


def test_jetson_packaging_files_and_dockerignore_hygiene():
    df = (REPO / "edge" / "Dockerfile.jetson").read_text()
    assert "FROM nvcr.io/nvidia/l4t-jetpack:" in df
    assert "gstreamer1.0-plugins-bad" in df  # provides h264parse for 3A direct HW mux
    assert "YOLO_AUTOINSTALL=False" in df
    assert "ENCODER_BACKENDS=nvv4l2h264enc,libx264" in df
    assert "ENCODER_GST_MUX=remux" in df
    assert "pypi.jetson-ai-lab.io/jp6/cu126" in df
    assert "libopenblas0" in df
    assert "libcudss-linux-aarch64" in df and "ADD --checksum=sha256:" in df
    assert "STOPSIGNAL SIGTERM" in df
    assert "HEALTHCHECK" in df

    ignore = (REPO / "edge" / ".dockerignore").read_text().splitlines()
    for must_ignore in (".env", "tests/", "tools/", "/models/", "engines/", "event_buffer/", "*.engine", "*.onnx"):
        assert must_ignore in ignore

    # P2-A08: compose binds RTMP to loopback by default & requires publish lock; MediaMTX has no all_others wildcard
    import yaml
    compose = (REPO / "deploy" / "docker-compose.edge.yml").read_text()
    assert "${MEDIAMTX_BIND_ADDR:-127.0.0.1}:1935:1935" in compose
    assert 'EDGE_REQUIRE_PUBLISH_LOCK: "1"' in compose
    assert yaml.safe_load(compose)["services"]["edge"]["environment"]["ENCODER_GST_MUX"] == "remux"
    mtx_cfg = yaml.safe_load((REPO / "deploy" / "mediamtx.yml").read_text())
    assert list(mtx_cfg["paths"].keys()) == ["live/stream"]
    assert "all_others" not in mtx_cfg["paths"]
    assert mtx_cfg.get("authInternalUsers")


def test_p1_a01_single_stuck_tracker_shutdown_respects_budget_and_busy_supervisor_lock():
    """P1-A01: Even with a single external_inference camera whose tracker holds _lock for 5s,
    shutdown() and supervisor.stop_all() must exit strictly within budget (and not block on _lock)."""
    entered = threading.Event()
    release = threading.Event()

    class _EM:
        def confirm(self, *a, **k): return object()
        def extend(self, *a): pass
        def finish(self, *a): pass
        def stop(self, timeout=1.0): return True

    class _Tracker:
        epoch = 0
        stats = {}
        def accepts(self, e, fid): return True
        def update(self, *a, **k):
            entered.set()
            release.wait(timeout=5.0)
            return None

    class _Det:
        profile = Profile.dynamic(1, 1, 1)
        def predict_batch(self, imgs):
            return [Detections([[10, 10, 40, 40]], [0.9], [0]) for _ in imgs]

    fb = FrameBuffer(camera_id=1)
    fb.set_frame(make_image(40))
    em = _EM()
    w = Worker(em, 1, framebuffer=fb, recognizer=_Det(), tracker=_Tracker(),
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    sched = InferenceScheduler(_Det(), async_post=True)
    sched.register(w)
    sched.step_once()
    assert entered.wait(timeout=2.0)

    sup = CameraSupervisor(lambda rt, src: None, None, scheduler=sched)
    sup.workers = {1: w}
    sup.sources = {1: ("rtsp", "fixed", "rtsp://1")}

    t0 = time.monotonic()
    clean = shutdown(sup, em, _EM(), timeout=0.6, scheduler=sched)
    elapsed = time.monotonic() - t0
    release.set()
    sched.stop(timeout=2.0)
    assert clean is False
    assert elapsed < 1.3
    assert w.fenced

    # Also verify supervisor.stop_all() does not hang indefinitely when supervisor._lock is held
    sup2 = CameraSupervisor(lambda rt, src: None, None)
    sup2.workers = {1: w}
    sup2._lock.acquire()
    try:
        t1 = time.monotonic()
        ok = sup2.stop_all(timeout=0.2)
        dt = time.monotonic() - t1
    finally:
        sup2._lock.release()
    assert ok is False and dt < 0.6


def test_p1_a02_worker_stop_propagates_capture_false_and_keeps_supervisor_draining():
    """P1-A02: If capture.stop() returns False, Worker.stop() returns False and
    CameraSupervisor keeps the worker in draining without starting a replacement."""
    from config import parse_config

    unblock = threading.Event()
    fb = FrameBuffer(camera_id=1)
    cap = BlockedCapture(unblock)

    class _EM:
        def confirm(self, *a, **k): return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _Det:
        profile = Profile.dynamic(1, 1, 1)

    created = []

    def factory(rt, src):
        w = Worker(_EM(), rt.camera.id, capture=cap, framebuffer=fb, recognizer=_Det(),
                   runtime=rt, external_inference=True)
        created.append((rt.camera.id, src))
        return w

    sup = CameraSupervisor(factory, None, serve_fixed=True, stop_timeout=0.1)
    cfg1 = parse_config({
        "version": 1,
        "cameras": [{"id": 1, "name": "C1", "kind": "fixed", "area_id": 1, "enabled": True,
                     "rtsp_url": "rtsp://host/a", "stream_path": "camera-1", "zones": []}],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1},
        "retention_days": 90,
    })
    assert sup.apply(cfg1) is True
    assert len(created) == 1

    # Change source URL while capture.stop() is stuck -> old worker stays draining, NO replacement started
    cfg2 = parse_config({
        "version": 2,
        "cameras": [{"id": 1, "name": "C1", "kind": "fixed", "area_id": 1, "enabled": True,
                     "rtsp_url": "rtsp://host/b", "stream_path": "camera-1", "zones": []}],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1},
        "retention_days": 90,
    })
    assert sup.apply(cfg2) is False
    assert 1 in sup.draining
    assert len(created) == 1  # never started a replacement prematurely

    # Unblock capture -> retry apply completes drain and starts replacement cleanly
    unblock.set()
    assert sup.apply(cfg2) is True
    assert 1 not in sup.draining and len(created) == 2
    assert sup.stop_all(timeout=1.0)


def test_p1_a03_removal_fences_before_unregister_preventing_late_alert():
    """P1-A03: Removing a camera fences the worker BEFORE waiting on scheduler.unregister(),
    so unblocking tracking cannot confirm an alert after removal begins."""
    from config import parse_config
    from tracking import Tracked, TrackResult

    in_tracker = threading.Event()
    release_tracker = threading.Event()
    alerts = []

    class _EM:
        def confirm(self, cid, fb, frames, *, admit=None, admit_lock=None, **kw):
            if admit is not None and not admit():
                return None
            alerts.append(cid)
            return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _SlowTracker:
        epoch = 0
        stats = {}
        def accepts(self, e, fid): return True
        def update(self, cid, epoch, fid, now, dets, img, size):
            in_tracker.set()
            release_tracker.wait(timeout=5.0)
            tr = Tracked((0, 1), 0, Obj(10, 10, 40, 40, 0, 0.9), True)
            return TrackResult(cid, epoch, fid, 0, [tr])

    class _Det:
        profile = Profile.dynamic(1, 1, 1)
        def predict_batch(self, imgs):
            return [Detections([[10, 10, 40, 40]], [0.9], [0]) for _ in imgs]

    fb = FrameBuffer(camera_id=1)
    sched = InferenceScheduler(_Det(), async_post=True)

    def factory(rt, src):
        return Worker(_EM(), rt.camera.id, framebuffer=fb, recognizer=_Det(), tracker=_SlowTracker(),
                      runtime=rt, external_inference=True)

    sup = CameraSupervisor(factory, None, serve_fixed=True, scheduler=sched, stop_timeout=1.0)
    cfg1 = parse_config({
        "version": 1,
        "cameras": [{"id": 1, "name": "C1", "kind": "fixed", "area_id": 1, "enabled": True,
                     "rtsp_url": "rtsp://host/a", "stream_path": "camera-1",
                     "zones": [{"id": "z1", "name": "Z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1},
        "retention_days": 90,
    })
    assert sup.apply(cfg1) is True
    fb.set_frame(make_image(50))
    sched.step_once()
    assert in_tracker.wait(timeout=2.0)

    # Start removing cam 1 on another thread; wait briefly until worker is fenced, then release tracker
    w = sup.workers[1]
    cfg2 = parse_config({
        "version": 2,
        "cameras": [],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1},
        "retention_days": 90,
    })
    removed = threading.Event()
    threading.Thread(target=lambda: (sup.apply(cfg2), removed.set()), daemon=True).start()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not w.fenced:
        time.sleep(0.01)
    assert w.fenced  # fenced BEFORE unregister finishes waiting on tracker!
    release_tracker.set()
    assert removed.wait(timeout=3.0)
    assert alerts == []  # zero alerts confirmed after removal started
    sched.stop(timeout=2.0)


def test_p2_a06_publish_lock_permission_missing_and_timeout_trigger_fallback(tmp_path, monkeypatch):
    """P2-A06: Inaccessible/missing (when required) or timed-out .publish.lock never skips
    locking silently; Detector activates explicit fallback cleanly."""
    import inference

    pub = tmp_path / "published"
    eng_dir = pub / "demo_engine"
    eng_dir.mkdir(parents=True)
    engine = eng_dir / "model.engine"
    engine.write_bytes(b"valid-engine")
    (eng_dir / "model.engine.json").write_text(json.dumps({
        "name": "demo_engine",
        "engine": {"sha256": inference.sha256_file(engine)},
        "validation": {"passed": True},
        "output": {"layout": "raw"},
        "model": {"nc": 1},
        "policy": {"quantize": 16, "nms": None},
        "input": {"shape": [1, 3, 128, 128]},
    }))
    fallback = tmp_path / "yolo26m.pt"
    fallback.write_bytes(b"pt-fallback")

    class FakeBackend:
        format = "pt"
        names = {0: "person"}
        task = "detect"
        stride = 32
        profile = Profile.dynamic(1, 1, 1)
        declared_final = False
        def prepare(self, x): return x
        def __call__(self, x):
            import numpy as np
            return np.zeros((x.shape[0], 5, 8400), dtype=np.float32)
        def synchronize(self): pass

    # 1) Missing lock when EDGE_REQUIRE_PUBLISH_LOCK=1 -> explicit fallback
    det1 = Detector(engine, fallback=fallback, device="cpu", warmup=1,
                    loader=lambda *a: FakeBackend(),
                    environ={"EDGE_REQUIRE_PUBLISH_LOCK": "1"})
    assert det1.fallback is not None and "publish lock" in det1.fallback["reason"]

    # 2) Existing lock with PermissionError -> explicit fallback (even with require_lock=0)
    lock_path = pub / ".publish.lock"
    lock_path.write_bytes(b"")
    real_open = os.open

    def deny_lock(p, *a, **k):
        if Path(p) == lock_path:
            raise PermissionError("permission denied")
        return real_open(p, *a, **k)

    monkeypatch.setattr(os, "open", deny_lock)
    det2 = Detector(engine, fallback=fallback, device="cpu", warmup=1,
                    loader=lambda *a: FakeBackend(),
                    environ={"EDGE_REQUIRE_PUBLISH_LOCK": "0"})
    assert det2.fallback is not None and "publish lock" in det2.fallback["reason"]
    monkeypatch.undo()

    # 3) Held exclusive lock exceeding timeout -> explicit fallback
    fd = os.open(lock_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        det3 = Detector(engine, fallback=fallback, device="cpu", warmup=1,
                        loader=lambda *a: FakeBackend(),
                        environ={"EDGE_PUBLISH_LOCK_TIMEOUT_S": "0.1"})
        assert det3.fallback is not None and "busy" in det3.fallback["reason"]
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # 4) P2-A06: lstat PermissionError on unreadable lock dir -> explicit fallback (never skipped!)
    real_lstat = os.lstat

    def deny_lstat(p, *a, **k):
        if Path(p) == lock_path:
            raise PermissionError("dir unreadable")
        return real_lstat(p, *a, **k)

    monkeypatch.setattr(os, "lstat", deny_lstat)
    det4 = Detector(engine, fallback=fallback, device="cpu", warmup=1,
                    loader=lambda *a: FakeBackend(),
                    environ={"EDGE_REQUIRE_PUBLISH_LOCK": "0"})
    assert det4.fallback is not None and "publish lock" in det4.fallback["reason"]
    monkeypatch.undo()

    # 5) P2-A06: FIFO at .publish.lock must NOT block past timeout -> fails promptly & falls back
    lock_path.unlink()
    os.mkfifo(lock_path)
    t0 = time.monotonic()
    det5 = Detector(engine, fallback=fallback, device="cpu", warmup=1,
                    loader=lambda *a: FakeBackend(),
                    environ={"EDGE_PUBLISH_LOCK_TIMEOUT_S": "0.05"})
    dt = time.monotonic() - t0
    assert dt < 0.25
    assert det5.fallback is not None and "regular file" in det5.fallback["reason"]


def test_p1_a01_worker_stop_bounded_when_eventmanager_cv_is_blocked(tmp_path):
    """P1-A01: Even when EventManager._cv is held busy during _close(), Worker.stop(0.04)
    returns False promptly within its deadline."""
    eb = EventBuffer(tmp_path / "ev")
    hb = Heartbeat(EdgeApi("http://offline.local", KEY), {}, interval_s=30)
    em = EventManager(eb, hb, post_empty_s=0.05, result_wait_s=0.05)

    class _Det:
        profile = Profile.dynamic(1, 1, 1)
        def recognize(self, im):
            return Detections([[10, 10, 40, 40]], [0.9], [0])

    fb = FrameBuffer(camera_id=1)
    w = Worker(em, 1, framebuffer=fb, recognizer=_Det(),
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    fb.set_frame(make_image(50))
    w.consume_detections(fb.get_frame(timeout=0), Detections([[10, 10, 40, 40]], [0.9], [0]))
    assert w.stats["alerts"] == 1

    # Hold EventManager._cv in another thread so em.finish() blocks during Worker._close()
    held = threading.Event()
    release = threading.Event()

    def hold_cv():
        with em._cv:
            held.set()
            release.wait(timeout=2.0)

    th = threading.Thread(target=hold_cv, daemon=True)
    th.start()
    assert held.wait(timeout=1.0)
    try:
        t0 = time.monotonic()
        ok = w.stop(timeout=0.04)
        dt = time.monotonic() - t0
    finally:
        release.set()
        th.join(timeout=2.0)
    assert ok is False
    assert dt < 0.15


def test_p1_a02_stop_all_keeps_draining_across_repeated_calls_until_stopped():
    """P1-A02: stop_all() must keep unfinished workers in draining so a second stop_all()
    while capture is still blocked continues returning False until it truly finishes."""
    unblock = threading.Event()
    fb = FrameBuffer(camera_id=1)
    cap = BlockedCapture(unblock)

    class _EM:
        def confirm(self, *a, **k): return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _Det:
        profile = Profile.dynamic(1, 1, 1)

    w = Worker(_EM(), 1, capture=cap, framebuffer=fb, recognizer=_Det(),
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    sup = CameraSupervisor(lambda rt, src: None, None)
    sup.workers = {1: w}
    sup.sources = {1: ("rtsp", "fixed", "rtsp://1")}

    assert sup.stop_all(timeout=0.05) is False
    assert 1 in sup.draining
    # Second call while capture is STILL blocked must STILL return False!
    assert sup.stop_all(timeout=0.05) is False
    assert 1 in sup.draining

    unblock.set()
    assert sup.stop_all(timeout=1.0) is True
    assert sup.draining == {}


def test_p1_a03_worker_created_concurrently_with_fence_all_is_fenced_and_cannot_alert():
    """P1-A03: A worker mid-creation inside factory() when fence_all() runs concurrently
    must be fenced immediately and never register unfenced or confirm an alert."""
    from config import parse_config

    in_factory = threading.Event()
    release_factory = threading.Event()
    alerts = []
    created = []

    class _EM:
        def confirm(self, cid, fb, frames, *, admit=None, admit_lock=None, **kw):
            if admit is not None and not admit():
                return None
            alerts.append(cid)
            return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _Det:
        profile = Profile.dynamic(1, 1, 1)

    def slow_factory(rt, src):
        fb = FrameBuffer(camera_id=rt.camera.id)
        w = Worker(_EM(), rt.camera.id, framebuffer=fb, recognizer=_Det(),
                   runtime=rt, external_inference=True)
        created.append(w)
        in_factory.set()
        release_factory.wait(timeout=3.0)
        return w

    sup = CameraSupervisor(slow_factory, None, serve_fixed=True)
    cfg = parse_config({
        "version": 1,
        "cameras": [{"id": 1, "name": "C1", "kind": "fixed", "area_id": 1, "enabled": True,
                     "rtsp_url": "rtsp://host/a", "stream_path": "camera-1",
                     "zones": [{"id": "z1", "name": "Z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1},
        "retention_days": 90,
    })
    done = threading.Event()
    threading.Thread(target=lambda: (sup.apply(cfg), done.set()), daemon=True).start()
    assert in_factory.wait(timeout=2.0)

    # Global fence fires while factory() is still running
    sup.fence_all()
    release_factory.set()
    assert done.wait(timeout=2.0)

    assert len(created) == 1
    assert created[0].fenced is True
    assert sup.workers == {}
    # Even if a frame were fed to the worker, it cannot confirm an alert
    created[0].framebuffer.set_frame(make_image(50))
    created[0].consume_detections(
        created[0].framebuffer.get_frame(timeout=0),
        Detections([[10, 10, 40, 40]], [0.9], [0]),
    )
    assert alerts == []


def test_r3_fence_all_during_stop_and_concurrent_draining_no_keyerror():
    """Round-3 P1 fixes:
    1) _stop() moves worker -> draining & fences atomically under _fence_lock so fence_all()
       can never miss a worker mid-removal.
    2) Concurrent _drain() and stop_all() never raise KeyError on double deletion of draining."""
    fb = FrameBuffer(camera_id=1)

    class _EM:
        def confirm(self, *a, **k): return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _Det:
        profile = Profile.dynamic(1, 1, 1)

    w = Worker(_EM(), 1, framebuffer=fb, recognizer=_Det(),
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    sup = CameraSupervisor(lambda rt, src: None, None)
    sup.workers = {1: w}
    sup.sources = {1: ("rtsp", "fixed", "rtsp://1")}

    # Hook _drain to run stop_all() concurrently while _drain() is stopping the same worker
    orig_drain = sup._drain
    errs = []

    def racing_drain(cid):
        t = threading.Thread(target=lambda: sup.stop_all(timeout=1.0), daemon=True)
        t.start()
        try:
            res = orig_drain(cid)
        except Exception as e:
            errs.append(e)
            raise
        finally:
            t.join(timeout=2.0)
        return res

    sup._drain = racing_drain
    sup._stop(1, "removed")
    assert errs == []
    assert w.fenced is True
    assert sup.draining == {}


def test_r3_worker_close_exception_returns_false():
    """Round-3 P2 fix: an exception inside machine.close() makes Worker.stop() return False."""
    class _EM:
        def confirm(self, *a, **k): return object()
        def extend(self, *a): pass
        def finish(self, *a): pass

    class _Det:
        profile = Profile.dynamic(1, 1, 1)

    fb = FrameBuffer(camera_id=1)
    w = Worker(_EM(), 1, framebuffer=fb, recognizer=_Det(),
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    w.machine.close = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("close boom"))
    assert w.stop(timeout=0.5) is False

    compose = (REPO / "deploy" / "docker-compose.edge.yml").read_text()
    assert "bluenviron/mediamtx:1@sha256:" in compose
    assert "Dockerfile.jetson" in compose
    assert "runtime: nvidia" in compose
    assert "stop_grace_period: 12s" in compose
    assert "EDGE_STOP_TIMEOUT_S: \"8\"" in compose
    assert "rtsp://mediamtx:8554/live/stream" in compose
    # Never hardcode secrets in compose
    assert "EDGE_API_KEY" not in compose
