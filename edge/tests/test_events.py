import base64
import uuid

import cv2
import numpy as np
import pytest
import requests

import eventemitter
from data import Frame, Obj
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from heartbeat import Heartbeat


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}", response=self)


class FakeHttp:
    """Replaces requests.request. `replies` maps (method, path-suffix) to a list
    of responses (or exceptions) handed out in order; the last one repeats."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def __call__(self, method, url, **kw):
        self.calls.append((method, url, kw))
        for (m, suffix), queue in self.replies.items():
            if m == method and url.endswith(suffix):
                reply = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(reply, Exception):
                    raise reply
                return reply
        raise AssertionError(f"unexpected {method} {url}")


@pytest.fixture
def http(monkeypatch):
    def install(replies):
        fake = FakeHttp(replies)
        monkeypatch.setattr(requests, "request", fake)
        monkeypatch.setattr(eventemitter.time, "sleep", lambda s: None)  # no real backoff
        return fake
    return install


EVENT_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")
ACK = {"id": str(EVENT_ID), "created": True, "has_snapshot": True, "has_clip": False,
       "clip_upload_url": f"/api/v1/edge/events/{EVENT_ID}/clip"}


def api():
    return EdgeApi("http://proxy/", "edge-secret")


# --- EdgeApi / EventEmitter: the wire contract -----------------------------

def test_event_then_clip_to_api_paths_with_edge_key(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
                 ("PUT", "/clip"): [FakeResponse(200, {"id": str(EVENT_ID), "size_bytes": 5})]})

    assert EventEmitter(api()).emit(EVENT_ID, {"camera_id": 1}, b"video")

    (m1, url1, kw1), (m2, url2, kw2) = fake.calls
    assert (m1, url1) == ("POST", f"http://proxy/api/v1/edge/events/{EVENT_ID}")
    assert kw1["json"] == {"camera_id": 1}
    assert kw1["headers"]["X-Edge-Key"] == "edge-secret"
    assert (m2, url2) == ("PUT", f"http://proxy/api/v1/edge/events/{EVENT_ID}/clip")
    assert kw2["data"] == b"video"
    assert kw2["headers"] == {"X-Edge-Key": "edge-secret", "Content-Type": "video/mp4"}


def test_clip_not_reuploaded_when_api_already_has_it(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(200, {**ACK, "created": False, "has_clip": True})]})
    assert EventEmitter(api()).emit(EVENT_ID, {}, b"video")
    assert [c[0] for c in fake.calls] == ["POST"]


def test_server_errors_and_dropped_connections_are_retried_with_same_id(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down"), FakeResponse(503),
                                                   FakeResponse(201, ACK)]})
    assert EventEmitter(api()).emit(EVENT_ID, {}, None)
    assert len(fake.calls) == 3
    assert {url for _, url, _ in fake.calls} == {f"http://proxy/api/v1/edge/events/{EVENT_ID}"}


def test_client_errors_are_not_retried_and_not_raised(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(401)]})
    assert EventEmitter(api()).emit(EVENT_ID, {}, b"video") is False
    assert len(fake.calls) == 1


def test_gives_up_after_retries(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(502)]})
    assert EventEmitter(api()).emit(EVENT_ID, {}, None) is False
    assert len(fake.calls) == 4  # 1 + 3 retries


# --- Heartbeat ---------------------------------------------------------------

CONFIG = {"version": 7, "cameras": [{"id": 3, "kind": "fixed", "enabled": True},
                                     {"id": 9, "kind": "drone", "enabled": True}]}


class FakeFrameBuffer:
    fps = 24
    last_frame_at = None

    def get_clip(self, detections):
        return b"clip", detections


def test_heartbeat_fetches_config_and_reports_drone_camera(http):
    import time
    fake = http({("GET", "/edge/config"): [FakeResponse(200, CONFIG)],
                 ("POST", "/edge/heartbeat"): [FakeResponse(200, {"config_changed": False})]})
    fb = FakeFrameBuffer()
    fb.last_frame_at = time.monotonic()
    hb = Heartbeat(api(), fb)

    hb.beat()

    assert hb.config_version == 7 and hb.camera_id == 9
    body = fake.calls[1][2]["json"]
    assert body["config_version"] == 7
    assert body["cameras"] == [{"camera_id": 9, "streaming": True}]


def test_heartbeat_refetches_config_when_api_says_changed(http):
    fake = http({("GET", "/edge/config"): [FakeResponse(200, CONFIG), FakeResponse(200, {**CONFIG, "version": 8})],
                 ("POST", "/edge/heartbeat"): [FakeResponse(200, {"config_changed": True})]})
    hb = Heartbeat(api(), FakeFrameBuffer())
    hb.beat()
    assert hb.config_version == 8
    assert hb._cameras() == [{"camera_id": 9, "streaming": False}]  # no frames yet


def test_camera_id_env_overrides_config(http):
    hb = Heartbeat(api(), FakeFrameBuffer(), camera_id=4)
    hb.config = CONFIG
    assert hb.camera_id == 4


def test_heartbeat_survives_api_down(http):
    http({("GET", "/edge/config"): [requests.ConnectionError("down")]})
    Heartbeat(api(), FakeFrameBuffer()).beat()  # must not raise


# --- EventManager: building the API's EdgeEventCreate ----------------------

class FakeHeartbeat:
    camera_id = 9
    config_version = 7


class FakeEmitter:
    def __init__(self):
        self.sent = None

    def emit(self, event_id, event, clip):
        self.sent = (event_id, event, clip)


def image(h=100, w=200):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_event_matches_api_schema():
    emitter = FakeEmitter()
    detections = [
        Frame(5, image(), [Obj(20, 10, 60, 50, 0, conf=0.6)], ts=1_700_000_000.5),
        Frame(6, image(), [Obj(50, 25, 150, 75, 0, conf=0.9)], ts=1_700_000_001.0),
    ]

    EventManager(FakeFrameBuffer(), emitter, FakeHeartbeat()).event_detection(detections)

    event_id, event, clip = emitter.sent
    assert isinstance(event_id, uuid.UUID) and clip == b"clip"
    assert set(event) == {"camera_id", "detected_at", "confidence", "bbox", "zone_id",
                          "config_version", "snapshot_base64"}
    assert event["camera_id"] == 9 and event["config_version"] == 7
    assert event["detected_at"] == "2023-11-14T22:13:20.500000+00:00"  # first frame's time
    assert event["confidence"] == 0.9                                   # best box
    assert event["bbox"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}  # normalised 0..1
    jpg = cv2.imdecode(np.frombuffer(base64.b64decode(event["snapshot_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpg.shape == (100, 200, 3)


def test_each_event_gets_a_new_id():
    emitter = FakeEmitter()
    em = EventManager(FakeFrameBuffer(), emitter, FakeHeartbeat())
    dets = [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.5)], ts=1.0)]
    em.event_detection(dets); first = emitter.sent[0]
    em.event_detection(dets); assert emitter.sent[0] != first


def test_event_without_camera_id_is_dropped_not_sent():
    emitter = FakeEmitter()
    hb = FakeHeartbeat(); hb.camera_id = None
    EventManager(FakeFrameBuffer(), emitter, hb).event_detection(
        [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.5)], ts=1.0)])
    assert emitter.sent is None


def test_event_failure_is_logged_not_raised(caplog):
    class BrokenBuffer:
        def get_clip(self, detections):
            raise IndexError("deque index out of range")

    em = EventManager(BrokenBuffer(), FakeEmitter(), FakeHeartbeat())
    em.event_detection([Frame(3, image(), [Obj(0, 0, 1, 1, 0, conf=0.5)]), Frame(9, image(), [])])

    assert "frames 3-9 failed" in caplog.text
