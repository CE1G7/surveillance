"""End-to-end EventManager + EventBuffer + EventEmitter + Heartbeat contract tests."""
import base64
import json
import uuid

import av
import cv2
import numpy as np
import requests

from conftest import KEY, FakeApi, FakeClock, FakeResponse, event_ack, make_image, make_jpeg, settle
from data import Frame, Obj
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from framebuffer import FrameBuffer
from heartbeat import Heartbeat

EVENT_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")
ACK = event_ack(EVENT_ID)
BODY = {
    "camera_id": 1, "detected_at": "2023-11-14T22:13:20.500000+00:00", "confidence": 0.9,
    "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}, "zone_id": None, "config_version": 3,
    "snapshot_base64": None,
}
CONFIG_V7 = {
    "version": 7,
    "cameras": [{"id": 2, "name": "Drone", "kind": "drone", "area_id": 1, "enabled": True,
                 "rtsp_url": None, "stream_path": "camera-2", "zones": []}],
    "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3},
    "retention_days": 90,
}


def _api():
    return EdgeApi("http://proxy/", KEY)


def test_event_then_clip_wire_contract(http, tmp_path, clock, mp4):
    fake = http({
        ("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
        ("PUT", "/clip"): [FakeResponse(200, {"id": str(EVENT_ID), "size_bytes": len(mp4)})],
    })
    buf = EventBuffer(tmp_path / "buf", clock=clock)
    buf.create_alert(EVENT_ID, BODY, make_jpeg(7))
    p = tmp_path / "c.mp4"
    p.write_bytes(mp4)
    buf.attach_clip(EVENT_ID, p)

    em = EventEmitter(_api(), buf, clock=clock, rand=lambda: 1.0)
    assert em.run_once("alerts") and em.run_once("clips")
    (m1, u1, k1), (m2, u2, k2) = fake.calls
    assert (m1, u1) == ("POST", f"http://proxy/api/v1/edge/events/{EVENT_ID}")
    assert {**k1["json"], "snapshot_base64": None} == BODY
    assert base64.b64decode(k1["json"]["snapshot_base64"]) == make_jpeg(7)
    assert k1["headers"] == {"X-Edge-Key": KEY}
    assert (m2, u2) == ("PUT", f"http://proxy/api/v1/edge/events/{EVENT_ID}/clip")
    assert k2["data"] == mp4 and k2["headers"]["Content-Type"] == "video/mp4"
    assert k2["headers"]["Content-Length"] == str(len(mp4))
    assert len(buf) == 0


def test_alert_posts_before_clip_and_retries_keep_same_id(http, tmp_path, clock, mp4):
    server = FakeApi()
    fake = http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down"), FakeResponse(503), server.post],
                 ("PUT", "/clip"): [server.put]})
    buf = EventBuffer(tmp_path / "buf", clock=clock)
    buf.create_alert(EVENT_ID, BODY, make_jpeg(3))
    em = EventEmitter(_api(), buf, clock=clock, rand=lambda: 1.0)
    settle(buf, em, clock=clock)
    assert len(fake.calls) == 3 and len({json.dumps(kw["json"], sort_keys=True) for _, _, kw in fake.calls}) == 1
    assert buf.get(EVENT_ID)["alert_sent"] is True

    p = tmp_path / "c.mp4"
    p.write_bytes(mp4)
    buf.attach_clip(EVENT_ID, p)
    assert em.run_once("clips")
    assert server.events[str(EVENT_ID)]["clip"] == mp4 and len(buf) == 0


def test_heartbeat_reports_cameras_applied_version_and_uptime(http):
    import time

    fake = http({
        ("POST", "/edge/heartbeat"): [FakeResponse(200, {"latest_config_version": 7, "config_changed": True})],
        ("GET", "/edge/config"): [FakeResponse(200, CONFIG_V7)],
    })
    live = type("FB", (), {"fps": 24, "last_frame_at": time.monotonic()})()
    idle = type("FB", (), {"fps": 24, "last_frame_at": None})()
    hb = Heartbeat(_api(), {2: live, 1: idle})
    hb.beat()
    assert hb.applied_config_version == 7
    body = fake.calls[0][2]["json"]
    assert body["config_version"] is None
    assert body["cameras"] == [{"camera_id": 2, "streaming": True}, {"camera_id": 1, "streaming": False}]


def test_event_manager_confirm_matches_api_schema_and_encodes_preroll_clip(tmp_path, clock):
    mono = FakeClock(100.0)
    buf = EventBuffer(tmp_path / "buf", clock=clock)
    hb = type("HB", (), {"config_version": 7})()
    mgr = EventManager(buf, hb, monotonic=mono)
    fb = FrameBuffer(10, 30, camera_id=4, monotonic=mono, clock=clock)

    box1 = [Obj(20, 10, 60, 50, 0, conf=0.6)]
    box2 = [Obj(50, 25, 150, 75, 0, conf=0.9)]
    session = None
    for i in range(10):
        fb.set_frame(make_image(i * 15, h=100, w=200), fps=10)
        if i == 3:
            f = fb.get_frame(timeout=0)
            hit1 = Frame(f.id, f.image, box1, ts=1_700_000_000.5, meta=f.meta, jpeg=f.jpeg)
        elif i == 4:
            f = fb.get_frame(timeout=0)
            hit2 = Frame(f.id, f.image, box2, ts=1_700_000_001.0, meta=f.meta, jpeg=f.jpeg)
            session = mgr.confirm(4, fb, [hit1, hit2], zone_id="yard")
        elif i == 6:
            f = fb.get_frame(timeout=0)
            mgr.extend(session, Frame(f.id, None, box2, ts=f.ts, meta=f.meta))
        mono.advance(0.1)

    payload = buf.load_alert_payload(session.uid)
    assert set(payload) == {"camera_id", "detected_at", "confidence", "bbox", "zone_id",
                            "config_version", "snapshot_base64"}
    assert payload["camera_id"] == 4 and payload["config_version"] == 7 and payload["zone_id"] == "yard"
    assert payload["detected_at"] == "2023-11-14T22:13:20.500000+00:00"
    assert payload["confidence"] == 0.9
    assert payload["bbox"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}
    jpg = cv2.imdecode(np.frombuffer(base64.b64decode(payload["snapshot_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpg.shape == (100, 200, 3)

    # finish() seals directly without a separate window thread
    mgr.finish(session)
    assert session.sealed is True
    assert mgr.encode_queue.run_one(block=False) is True
    assert buf.get(session.uid)["clip_ready"] is True
    with av.open(str(buf.clip_path(session.uid))) as c:
        assert len(list(c.decode(video=0))) == 10


def test_event_manager_seals_in_extend_when_max_clip_reached(tmp_path, clock):
    mono = FakeClock(100.0)
    buf = EventBuffer(tmp_path / "buf", clock=clock)
    mgr = EventManager(buf, type("HB", (), {"config_version": 1})(), pre_event_s=1.0, max_clip_s=2.0, monotonic=mono)
    fb = FrameBuffer(10, 30, camera_id=1, monotonic=mono, clock=clock)
    box = [Obj(10, 10, 30, 30, 0, conf=0.9)]

    fb.set_frame(make_image(10), fps=10)
    f0 = fb.get_frame(timeout=0)
    session = mgr.confirm(1, fb, [Frame(f0.id, f0.image, box, ts=1.0, meta=f0.meta, jpeg=f0.jpeg)])
    assert not session.sealed
    mono.advance(1.5)  # started_mono = 99.0 -> 101.5 - 99.0 = 2.5 >= max_clip_s (2.0)
    fb.set_frame(make_image(20), fps=10)
    f1 = fb.get_frame(timeout=0)
    mgr.extend(session, Frame(f1.id, None, box, ts=2.5, meta=f1.meta))
    assert session.sealed is True
    assert mgr.encode_queue.run_one(block=False) is True
    assert buf.get(session.uid)["clip_ready"] is True


def test_event_manager_handles_snapshot_failure_and_empty_detections(tmp_path, clock, monkeypatch, caplog):
    import EventManager as em_mod

    buf = EventBuffer(tmp_path / "buf", clock=clock)
    mgr = EventManager(buf, type("HB", (), {"config_version": 1})())
    bad = mgr.confirm(1, type("FB", (), {"fps": 10})(), [Frame(0, make_image(), [])])
    assert bad.rejected and mgr.stats["lost_alerts"] == 1 and "could not build" in caplog.text

    monkeypatch.setattr(em_mod, "snapshot_jpeg", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    s = mgr.confirm(1, type("FB", (), {"fps": 10})(), [Frame(1, make_image(), [Obj(0, 0, 10, 10, 0, 0.8)], ts=1.0)])
    assert not s.rejected and buf.load_alert_payload(s.uid)["snapshot_base64"] is None
    mgr.finish(s)
    assert mgr.encode_queue.run_one(block=False) is True
    assert buf.get(s.uid)["clip_ready"] is True
