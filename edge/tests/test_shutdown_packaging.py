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

    em = EventManager(eb, hb, backends=[_SlowEncoder()], post_empty_s=0.05, result_wait_s=0.05)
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
    shutdown(sup, em, emitter, timeout=1.2, heartbeat=hb, scheduler=sched, api=api)
    elapsed = time.monotonic() - t0
    enc_release.set()
    unblock_rtsp.set()
    unblock_http.set()

    # Parallel stop_all + single deadline keeps total elapsed strictly bounded near budget!
    assert elapsed < 2.2
    assert all(c.stop_called.is_set() for c in caps)
    assert w1.fenced and w2.fenced
    assert sched.camera_ids() == []

    # Next startup while API is STILL offline: EventBuffer reconciles the persisted entry
    eb2 = EventBuffer(buf_dir)
    assert eb2.ids() == [uid]
    st = eb2.state(uid)
    assert st["alert"] == "pending"  # never lost, ready to retry once API returns
    # Seal/reconcile locally with real libx264 encoder even while API stays offline
    em2 = EventManager(eb2, hb)
    em2.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = eb2.state(uid)
            if cur.get("clip") in ("ready", "none") or cur.get("recording") == "done":
                break
            time.sleep(0.05)
        assert eb2.state(uid)["alert"] == "pending"
    finally:
        em2.stop(timeout=3.0)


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
    assert "STOPSIGNAL SIGTERM" in df
    assert "HEALTHCHECK" in df

    ignore = (REPO / "edge" / ".dockerignore").read_text().splitlines()
    for must_ignore in (".env", "tests/", "tools/", "/models/", "engines/", "event_buffer/", "*.engine", "*.onnx"):
        assert must_ignore in ignore

    compose = (REPO / "deploy" / "docker-compose.edge.yml").read_text()
    assert "bluenviron/mediamtx:1@sha256:" in compose
    assert "Dockerfile.jetson" in compose
    assert "runtime: nvidia" in compose
    assert "stop_grace_period: 12s" in compose
    assert "EDGE_STOP_TIMEOUT_S: \"8\"" in compose
    assert "rtsp://mediamtx:8554/live/stream" in compose
    # Never hardcode secrets in compose
    assert "EDGE_API_KEY" not in compose
