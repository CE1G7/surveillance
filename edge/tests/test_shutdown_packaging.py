"""Graceful shutdown bounds, EdgeApi cancellation, health file and Jetson packaging hygiene."""
import json
import os
import threading
import time
from pathlib import Path

import pytest
import requests

from conftest import KEY, make_image
from data import Frame, Obj
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from main import shutdown, write_health
from scheduler import InferenceScheduler
from supervisor import CameraSupervisor
from tracking import Detections
from worker import Worker, default_runtime

REPO = Path(__file__).resolve().parents[2]


class BlockedCapture:
    def __init__(self, unblock: threading.Event):
        self.unblock = unblock
        self.stop_called = threading.Event()
        self.streaming = False

    def start(self): pass
    def stop(self, timeout=None):
        self.stop_called.set()
        return self.unblock.wait(timeout=timeout)


def test_shutdown_bounded_under_blocked_capture_encoder_and_http_recovers_alert(tmp_path):
    unblock = threading.Event()
    enc_entered, enc_release = threading.Event(), threading.Event()
    buf_dir = tmp_path / "events"
    eb = EventBuffer(buf_dir)
    api = EdgeApi("http://offline.local", KEY, timeout=5, retries=3, backoff_s=5.0)
    api.send = lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("offline"))
    hb = Heartbeat(api, {}, interval_s=30, retry_s=30)

    class SlowEnc:
        name = "slow-enc"
        def open(self, path, w, h, rate):
            enc_entered.set()
            enc_release.wait(timeout=5.0)
            raise RuntimeError("interrupted")

    em = EventManager(eb, hb, backends=[SlowEnc()], post_empty_s=0.05)
    em.start()
    emitter = EventEmitter(api, eb, idle_s=0.05)
    emitter.start()

    det = type("D", (), {"batch_max": 2, "predict_batch": lambda self, imgs: [Detections([], [], []) for _ in imgs]})()
    sched = InferenceScheduler(det)
    sched.start()

    fb = FrameBuffer(camera_id=1)
    fb.set_frame(make_image(50))
    cap = BlockedCapture(unblock)
    w = Worker(em, 1, capture=cap, framebuffer=fb, recognizer=det,
               runtime=default_runtime(1, min_frames=1), external_inference=True)
    sup = CameraSupervisor(lambda rt, src: None, hb, scheduler=sched)
    sup.workers, sup.sources = {1: w}, {1: ("rtsp", "fixed", "rtsp://1")}
    sched.register(w)

    frame = fb.get_frame(timeout=0)
    hit = Frame(frame.id, frame.image, [Obj(10, 10, 40, 40, 0, 0.9)], frame.ts, meta=frame.meta, jpeg=frame.jpeg)
    s = em.confirm(1, fb, [hit], zone_id="z1", config_version=1)
    em.finish(s)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (eb.ids() and enc_entered.is_set()):
        time.sleep(0.02)
    uid = eb.ids()[0]

    t0 = time.monotonic()
    clean = shutdown(sup, em, emitter, timeout=1.0, heartbeat=hb, scheduler=sched, api=api)
    assert clean is False and (time.monotonic() - t0) < 2.0 and cap.stop_called.is_set()

    enc_release.set()
    unblock.set()
    assert em.stop(timeout=3.0) and emitter.stop(timeout=3.0) and w.stop(timeout=2.0)

    # Restart recovers persisted Phase A alert
    eb2 = EventBuffer(buf_dir)
    assert eb2.ids() == [uid] and eb2.get(uid)["alert_sent"] is False


def test_edge_api_cancel_interrupts_retry_sleep():
    api = EdgeApi("http://offline.local", KEY, timeout=1, retries=3, backoff_s=10.0)
    api.send = lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down"))
    done = threading.Event()
    t0 = time.monotonic()
    threading.Thread(target=lambda: (pytest.raises(requests.ConnectionError, api.request, "GET", "/api/v1/edge/config"),
                                     done.set()), daemon=True).start()
    time.sleep(0.05)
    api.cancel()
    assert done.wait(timeout=1.0) and (time.monotonic() - t0) < 1.0


def test_health_file_and_jetson_packaging_hygiene(tmp_path):
    hf = tmp_path / "health" / "edge_health.json"
    write_health(hf, {"pid": os.getpid(), "ts": 123.4, "consumer_healthy": True})
    assert json.loads(hf.read_text())["pid"] == os.getpid() and not list(hf.parent.glob("*.tmp"))

    df = (REPO / "edge" / "Dockerfile.jetson").read_text()
    for token in ("FROM nvcr.io/nvidia/l4t-jetpack:", "YOLO_AUTOINSTALL=False",
                  "ENCODER_BACKENDS=nvv4l2h264enc,libx264", "STOPSIGNAL SIGTERM", "HEALTHCHECK"):
        assert token in df

    ignore = (REPO / "edge" / ".dockerignore").read_text().splitlines()
    for item in (".env", "tests/", "tools/", "/models/", "engines/", "event_buffer/", "*.engine"):
        assert item in ignore

    import yaml
    compose = (REPO / "deploy" / "docker-compose.edge.yml").read_text()
    assert "${MEDIAMTX_BIND_ADDR:-127.0.0.1}:1935:1935" in compose
    assert "EDGE_API_KEY" not in compose
    assert yaml.safe_load(compose)["services"]["edge"]["environment"]["ENCODER_GST_MUX"] == "remux"
    mtx = yaml.safe_load((REPO / "deploy" / "mediamtx.yml").read_text())
    assert list(mtx["paths"].keys()) == ["live/stream"] and "all_others" not in mtx["paths"]
