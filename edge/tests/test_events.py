import base64
import json
import uuid

import cv2
import numpy as np
import pytest
import requests

from conftest import KEY, FakeApi, FakeResponse, event_ack, make_image, make_jpeg, settle
from data import Frame, Obj
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from heartbeat import Heartbeat

EVENT_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")
ACK = event_ack(EVENT_ID)
BODY = {"camera_id": 1, "detected_at": "2023-11-14T22:13:20.500000+00:00", "confidence": 0.9,
        "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}, "zone_id": None, "config_version": 3,
        "snapshot_base64": None}


def api():
    return EdgeApi("http://proxy/", KEY)


@pytest.fixture
def buffer(tmp_path, clock):
    return EventBuffer(tmp_path / "buffer", clock=clock)


def emitter_for(buffer, clock, **kw):
    return EventEmitter(api(), buffer, clock=clock, rand=lambda: 1.0, **kw)


def ready_event(buffer, mp4, uid=EVENT_ID, body=BODY, snapshot=b""):
    """An alert on disk whose recording is already encoded."""
    buffer.begin(uid, body, snapshot or None)
    buffer.append(uid, 0, make_jpeg())
    buffer.close(uid)
    assert buffer.publish(buffer.reserve("encode", uid), mp4)


# --- EdgeApi / EventEmitter: the wire contract -----------------------------

def test_event_then_clip_to_api_paths_with_edge_key(http, buffer, clock, mp4):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
                 ("PUT", "/clip"): [FakeResponse(200, {"id": str(EVENT_ID), "size_bytes": len(mp4)})]})
    ready_event(buffer, mp4, snapshot=make_jpeg(7))
    emitter = emitter_for(buffer, clock)

    assert emitter.run_once("alerts") and emitter.run_once("clips")

    (m1, url1, kw1), (m2, url2, kw2) = fake.calls
    assert (m1, url1) == ("POST", f"http://proxy/api/v1/edge/events/{EVENT_ID}")
    assert {**kw1["json"], "snapshot_base64": None} == BODY
    assert base64.b64decode(kw1["json"]["snapshot_base64"]) == make_jpeg(7)
    assert kw1["headers"] == {"X-Edge-Key": KEY}
    assert kw1["timeout"] == 10
    assert (m2, url2) == ("PUT", f"http://proxy/api/v1/edge/events/{EVENT_ID}/clip")
    assert kw2["data"] == mp4
    assert kw2["headers"] == {"X-Edge-Key": KEY, "Content-Type": "video/mp4"}
    assert kw2["timeout"] == 120
    assert len(buffer) == 0 and emitter.stats["delivered"] == 1 and emitter.stats["clips"] == 1


def test_clip_not_reuploaded_when_api_already_has_it(http, buffer, clock, mp4):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(200, {**ACK, "created": False, "has_clip": True})]})
    ready_event(buffer, mp4)
    emitter = emitter_for(buffer, clock)
    settle(buffer, emitter, clock=clock)
    assert fake.methods() == ["POST"]
    assert len(buffer) == 0


def test_alert_is_posted_while_recording_is_still_open(http, buffer, clock, mp4):
    # The alert no longer waits for the episode, the gap fill or the encoder.
    server = FakeApi()
    fake = http(server.replies())
    buffer.begin(EVENT_ID, BODY)
    emitter = emitter_for(buffer, clock)

    assert emitter.run_once("alerts")
    assert fake.methods() == ["POST"]
    assert buffer.state(EVENT_ID)["recording"] == "open"
    assert buffer.state(EVENT_ID)["upload"] == "waiting"
    assert not emitter.run_once("clips")  # nothing to upload yet

    buffer.append(EVENT_ID, 0, make_jpeg())
    buffer.close(EVENT_ID)
    assert buffer.publish(buffer.reserve("encode"), mp4)
    assert emitter.run_once("clips")
    assert fake.methods() == ["POST", "PUT"]
    assert server.events[str(EVENT_ID)]["clip"] == mp4 and len(buffer) == 0


def test_retries_reuse_the_same_id_and_body(http, buffer, clock):
    fake = http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down"), FakeResponse(503),
                                                   FakeResponse(201, ACK)]})
    buffer.begin(EVENT_ID, BODY, make_jpeg(3))
    emitter = emitter_for(buffer, clock)
    settle(buffer, emitter, clock=clock)
    assert len(fake.calls) == 3
    assert {url for _, url, _ in fake.calls} == {f"http://proxy/api/v1/edge/events/{EVENT_ID}"}
    assert len({json.dumps(kw["json"], sort_keys=True) for _, _, kw in fake.calls}) == 1
    assert buffer.state(EVENT_ID)["alert"] == "confirmed"


def test_api_client_only_talks_to_its_own_host():
    with pytest.raises(ValueError):
        api().send("PUT", "https://elsewhere.example/upload", timeout=1)
    with pytest.raises(ValueError):
        api().send("PUT", "//elsewhere.example/upload", timeout=1)


# --- Heartbeat ---------------------------------------------------------------

class FakeFrameBuffer:
    fps = 24
    last_frame_at = None


CONFIG_V7 = {"version": 7, "cameras": [
    {"id": 2, "name": "Drone", "kind": "drone", "area_id": 1, "enabled": True, "rtsp_url": None,
     "stream_path": "camera-2", "zones": []}],
    "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3}, "retention_days": 90}


def test_heartbeat_reports_cameras_applied_version_and_uptime(http):
    import time
    fake = http({("POST", "/edge/heartbeat"): [FakeResponse(200, {"latest_config_version": 7, "config_changed": True})],
                 ("GET", "/edge/config"): [FakeResponse(200, CONFIG_V7)]})
    live, idle = FakeFrameBuffer(), FakeFrameBuffer()
    live.last_frame_at = time.monotonic()
    hb = Heartbeat(api(), {2: live, 1: idle})

    hb.beat()

    assert hb.latest_config_version == 7 and hb.applied_config_version == 7 and hb.config_version == 7
    body = fake.calls[0][2]["json"]
    assert body["config_version"] is None  # nothing applied before this beat
    assert isinstance(body["uptime_seconds"], int) and body["uptime_seconds"] >= 0
    assert body["cameras"] == [{"camera_id": 2, "streaming": True},
                               {"camera_id": 1, "streaming": False}]  # no frames yet
    assert "If-None-Match" not in fake.calls[1][2]["headers"]  # no valid copy yet


def test_heartbeat_api_down_is_raised_for_the_loop_to_log(http):
    http({("POST", "/edge/heartbeat"): [requests.ConnectionError("down")]})
    hb = Heartbeat(api(), {})
    with pytest.raises(requests.ConnectionError):
        hb.beat()
    assert hb.applied_config_version is None and hb.latest_config_version is None and hb.degraded


# --- EventManager: building the API's EdgeEventCreate ----------------------

class FakeHeartbeat:
    config_version = 7


class RingBuffer:
    """A frame source without the evidence ring (tools, doubles): the manager then
    records the analysed frames it is handed, as in 1A."""
    fps = 12.5

    def __init__(self, ids):
        self.ids = set(ids)


def image(h=100, w=200):
    return np.zeros((h, w, 3), dtype=np.uint8)


def manager_for(buffer, clock):
    return EventManager(buffer, FakeHeartbeat(), clock=clock)


def test_event_matches_api_schema(buffer, clock):
    detections = [
        Frame(5, image(), [Obj(20, 10, 60, 50, 0, conf=0.6)], ts=1_700_000_000.5),
        Frame(6, image(), [Obj(50, 25, 150, 75, 0, conf=0.9)], ts=1_700_000_001.0),
    ]
    manager = manager_for(buffer, clock)

    session = manager.confirm(9, RingBuffer([]), detections)
    assert len(buffer) == 0  # nothing touches the disk on the inference thread
    manager.process_queue()

    assert session.accepted.is_set() and manager.persist_ms
    event = buffer.reserve("post").payload()
    assert set(event) == {"camera_id", "detected_at", "confidence", "bbox", "zone_id",
                          "config_version", "snapshot_base64"}
    assert event["camera_id"] == 9 and event["config_version"] == 7
    assert event["detected_at"] == "2023-11-14T22:13:20.500000+00:00"  # first frame's time
    assert event["confidence"] == 0.9                                   # best box
    assert event["bbox"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}  # normalised 0..1
    assert event["zone_id"] is None
    jpg = cv2.imdecode(np.frombuffer(base64.b64decode(event["snapshot_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpg.shape == (100, 200, 3)
    assert buffer.state(session.uid)["fps"] == 12.5


def test_each_event_gets_a_new_id(buffer, clock):
    manager = manager_for(buffer, clock)
    dets = [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.5)], ts=1.0)]
    first = manager.confirm(9, RingBuffer([]), dets)
    second = manager.confirm(9, RingBuffer([]), dets)
    manager.process_queue()
    assert first.uid != second.uid and set(buffer.ids()) == {first.uid, second.uid}


def test_snapshot_failure_keeps_the_alert_without_snapshot(buffer, clock, monkeypatch):
    import EventManager as em_module

    def broken(*args):
        raise ValueError("encoder down")

    monkeypatch.setattr(em_module, "snapshot_jpeg", broken)
    manager = manager_for(buffer, clock)
    session = manager.confirm(9, RingBuffer([]), [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.5)], ts=1.0)])
    manager.process_queue()
    assert session.accepted.is_set()
    assert buffer.reserve("post").payload()["snapshot_base64"] is None


def test_unbuildable_alert_is_logged_not_raised(buffer, clock, caplog):
    manager = manager_for(buffer, clock)
    session = manager.confirm(9, RingBuffer([]), [Frame(3, image(), [])])  # no boxes at all
    assert session.rejected and manager.stats["lost_alerts"] == 1
    assert "could not build the alert" in caplog.text


def test_recording_covers_preroll_hits_and_captured_frames_between_them(buffer, clock):
    from framebuffer import FrameBuffer
    mono = FakeClockMono(100.0)
    fb = FrameBuffer(10, 30, camera_id=4, monotonic=mono, clock=clock)
    manager = EventManager(buffer, FakeHeartbeat(), clock=clock, monotonic=mono)
    box = [Obj(10, 10, 30, 30, 0, conf=0.8)]
    metas = {}
    for i in range(12):
        metas[i] = fb.set_frame(image(48, 64), fps=10)
        if i in (2, 5, 8):  # analysed hits; 3, 4, 6, 7 captured but never analysed
            frame = fb.get_frame(timeout=0.1)
            hit = Frame(frame.id, None, box, frame.ts, meta=frame.meta)
            if i == 2:
                session = manager.confirm(4, fb, [hit])
            else:
                manager.extend(session, hit)
            fb.annotate(frame.meta, box)
        mono.advance(0.1)
    manager.finish(session)
    mono.advance(3.5)
    while manager.record_once():
        pass
    manager.process_queue()

    job = buffer.reserve("encode")
    ids = [int(p.stem.split("-")[1]) for p in job.frames()]
    assert ids == list(range(0, 12))  # preroll 0-1, hits, gaps and post-roll 9-11
    index = job.index()
    assert [i for i in ids if index[i]["boxes"]] == [2, 5, 8]  # boxes only on their own frames
    assert index[3]["boxes"] is None and index[0]["t"] == metas[0].captured_mono
    window = buffer.state(session.uid)["window"]
    assert window["reason"] == "stream_idle" and window["preroll_complete"] is False  # no frame after 11
    assert window["preroll_s"] == pytest.approx(0.2) and window["unanalysed"] == 9
    buffer.complete(job, error="test", retry_at=clock() + 1)
    assert manager.encode_once() is False  # backoff respected
    clock.advance(1)
    assert manager.encode_once()
    state = buffer.state(session.uid)
    assert state["recording"] == "ready" and state["clip"]["size"] > 0


class FakeClockMono:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds
