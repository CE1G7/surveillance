import base64
import uuid

import cv2
import numpy as np
import pytest
import requests

import eventemitter
from data import Frame, Obj
from detection_config import AppliedConfig, DetectionSettings
from eventbuffer import EventBuffer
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


# --- EventBuffer: holding events while the API is unreachable --------------

def test_unreachable_api_buffers_event_and_flush_sends_it_later(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    emitter = EventEmitter(api(), buffer)
    http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down")]})

    assert emitter.emit(EVENT_ID, {"camera_id": 1}, b"video") is False
    assert len(buffer) == 1

    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
                 ("PUT", "/clip"): [FakeResponse(200, {})]})
    assert emitter.flush() == 1
    assert len(buffer) == 0
    assert fake.calls[0][2]["json"] == {"camera_id": 1}  # same id, same body
    assert fake.calls[1][2]["data"] == b"video"


def test_clip_lost_after_event_created_is_uploaded_on_flush(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    emitter = EventEmitter(api(), buffer)
    http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
          ("PUT", "/clip"): [requests.ConnectionError("down")]})
    assert emitter.emit(EVENT_ID, {}, b"video") is False
    assert len(buffer) == 1

    # The API already has the event: it answers 200 created=false, without the clip yet.
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(200, {**ACK, "created": False})],
                 ("PUT", "/clip"): [FakeResponse(200, {})]})
    assert emitter.flush() == 1
    assert [(m, url) for m, url, _ in fake.calls] == [
        ("POST", f"http://proxy/api/v1/edge/events/{EVENT_ID}"),
        ("PUT", f"http://proxy/api/v1/edge/events/{EVENT_ID}/clip")]
    assert fake.calls[1][2]["data"] == b"video"
    assert len(buffer) == 0


def test_while_offline_new_events_are_queued_without_trying(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    emitter = EventEmitter(api(), buffer)
    http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down")]})
    emitter.emit(EVENT_ID, {}, None)

    fake = http({})
    other = uuid.uuid4()
    assert emitter.emit(other, {}, None) is False
    assert fake.calls == []
    assert [i.event_id for i in buffer.pending()] == [EVENT_ID, other]  # oldest first


def test_flush_stops_at_first_unreachable_and_keeps_the_rest(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    buffer.put(EVENT_ID, {}, None)
    buffer.put(uuid.uuid4(), {}, None)
    fake = http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down")]})

    assert EventEmitter(api(), buffer).flush() == 0
    assert len(buffer) == 2
    assert {url for _, url, _ in fake.calls} == {f"http://proxy/api/v1/edge/events/{EVENT_ID}"}


def test_rejected_events_are_not_buffered(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(422)]})
    assert EventEmitter(api(), buffer).emit(EVENT_ID, {}, None) is False
    assert len(buffer) == 0


def test_buffer_drops_oldest_when_full_and_survives_restart(tmp_path):
    ids = [uuid.uuid4() for _ in range(3)]
    buffer = EventBuffer(tmp_path, max_events=2)
    for i in ids:
        buffer.put(i, {"n": str(i)}, b"clip")
    (tmp_path / ".half-written").mkdir()  # as if the edge died mid-write

    reopened = EventBuffer(tmp_path, max_events=2)
    items = reopened.pending()
    assert [i.event_id for i in items] == ids[1:]
    assert items[0].load() == ({"n": str(ids[1])}, b"clip")
    assert not (tmp_path / ".half-written").exists()


# --- Heartbeat ---------------------------------------------------------------

class FakeFrameBuffer:
    fps = 24
    last_frame_at = None

    def get_clip(self, detections, *, confidence_threshold=None):
        self.clip_threshold = confidence_threshold
        return b"clip", detections


def test_heartbeat_reports_cameras_and_applies_latest_config(http):
    import time
    fake = http({
        ("POST", "/edge/heartbeat"): [FakeResponse(200, {"latest_config_version": 7, "config_changed": True})],
        ("GET", "/edge/config"): [FakeResponse(200, {"version": 7, "detection": {
            "confidence_threshold": 0.65, "cooldown_seconds": 18, "min_frames": 4,
        }})],
    })
    live, idle = FakeFrameBuffer(), FakeFrameBuffer()
    live.last_frame_at = time.monotonic()
    hb = Heartbeat(api(), {2: live, 1: idle})

    hb.beat()

    assert hb.config_version == 7
    assert hb.config.detection == DetectionSettings(0.65, 18, 4)
    body = fake.calls[0][2]["json"]
    assert body["config_version"] == 0  # what the edge had before this beat
    assert body["cameras"] == [{"camera_id": 2, "streaming": True},
                               {"camera_id": 1, "streaming": False}]  # no frames yet


def test_heartbeat_keeps_applied_config_until_valid_update_is_fetched(http):
    known_good = {"version": 3, "detection": {"confidence_threshold": 0.4, "cooldown_seconds": 8, "min_frames": 2}}
    next_config = {"version": 4, "detection": {**known_good["detection"], "confidence_threshold": 0.7}}
    fake = http({
        ("GET", "/edge/config"): [
            FakeResponse(200, known_good), FakeResponse(404),
            FakeResponse(200, {"version": 4, "detection": {}}), FakeResponse(200, next_config),
        ],
        ("POST", "/edge/heartbeat"): [FakeResponse(200, {"latest_config_version": 4, "config_changed": True})],
    })
    hb = Heartbeat(api(), {})
    hb.sync_config()
    initial = hb.config
    assert initial.version == 3
    hb.beat()
    hb.beat()
    assert hb.config is initial
    hb.beat()
    hb.beat()
    assert hb.config == AppliedConfig(4, DetectionSettings(0.7, 8, 2))
    assert [call[2]["json"]["config_version"] for call in fake.calls if call[0] == "POST"] == [3, 3, 3, 4]
    assert sum(call[0] == "GET" for call in fake.calls) == 4


def test_heartbeat_api_down_is_raised_for_the_loop_to_log(http):
    http({("POST", "/edge/heartbeat"): [requests.ConnectionError("down")]})
    hb = Heartbeat(api(), {})
    with pytest.raises(requests.ConnectionError):
        hb.beat()
    assert hb.config_version == 0


def test_heartbeat_reports_elapsed_process_uptime(http, monkeypatch):
    fake = http({("POST", "/edge/heartbeat"): [FakeResponse(200, {"latest_config_version": 0})]})
    times = iter([100.0, 100.9, 134.2])
    monkeypatch.setattr("heartbeat.time.monotonic", lambda: next(times))
    hb = Heartbeat(api(), {})

    hb.beat()
    hb.beat()

    assert [call[2]["json"]["uptime_seconds"] for call in fake.calls] == [0, 34]


# --- EventManager: building the API's EdgeEventCreate ----------------------

class FakeHeartbeat:
    config_version = 7


class FakeEmitter:
    def __init__(self):
        self.events = []
        self.clips = []

    def submit_event(self, event_id, event):
        self.events.append((event_id, event))

    def submit_clip(self, event_id, event, clip):
        self.clips.append((event_id, event, clip))


def image(h=100, w=200):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_alert_matches_api_schema_and_is_sent_without_a_clip():
    emitter = FakeEmitter()
    detections = [
        Frame(5, image(), [Obj(20, 10, 60, 50, 0, conf=0.6)], ts=1_700_000_000.5),
        Frame(6, image(), [Obj(50, 25, 150, 75, 0, conf=0.9)], ts=1_700_000_001.0),
    ]

    started = EventManager(emitter, FakeHeartbeat()).event_started(detections, 9)

    [(event_id, event)] = emitter.events
    assert emitter.clips == []
    assert isinstance(event_id, uuid.UUID) and started.id == event_id and started.body is event
    assert set(event) == {"camera_id", "detected_at", "confidence", "bbox", "zone_id",
                          "config_version", "snapshot_base64"}
    assert event["camera_id"] == 9 and event["config_version"] == 7
    assert event["detected_at"] == "2023-11-14T22:13:20.500000+00:00"  # first frame's time
    assert event["confidence"] == 0.9                                   # best box so far
    assert event["bbox"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}  # normalised 0..1
    jpg = cv2.imdecode(np.frombuffer(base64.b64decode(event["snapshot_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpg.shape == (100, 200, 3)


def test_clip_follows_for_the_same_event_with_captured_config():
    emitter = FakeEmitter()
    buffer = FakeFrameBuffer()
    config = AppliedConfig(5, DetectionSettings(0.6, 8, 2))
    frames = [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.8)], ts=1.0)]
    em = EventManager(emitter, FakeHeartbeat())

    started = em.event_started(frames, 9, config=config)
    em.event_finished(started, frames + [Frame(2, image(), [], ts=2.0)], buffer, config=config)

    assert emitter.events[0][1]["config_version"] == 5
    assert emitter.clips == [(started.id, started.body, b"clip")]
    assert buffer.clip_threshold == 0.6


def test_each_event_gets_a_new_id():
    emitter = FakeEmitter()
    em = EventManager(emitter, FakeHeartbeat())
    dets = [Frame(1, image(), [Obj(0, 0, 10, 10, 0, conf=0.5)], ts=1.0)]
    first, second = em.event_started(dets, 9), em.event_started(dets, 9)
    assert first.id != second.id


def test_failures_are_logged_not_raised(caplog):
    class BrokenBuffer:
        def get_clip(self, detections):
            raise IndexError("deque index out of range")

    em = EventManager(FakeEmitter(), FakeHeartbeat())
    assert em.event_started([Frame(3, image(), [])], 9) is None
    assert "alert for frames 3-3 failed" in caplog.text

    frames = [Frame(3, image(), [Obj(0, 0, 1, 1, 0, conf=0.5)]), Frame(9, image(), [])]
    em.event_finished(em.event_started(frames, 9), frames, BrokenBuffer())
    assert "(frames 3-9) failed" in caplog.text


# --- EventEmitter: alert first, clip later -----------------------------------

def test_clip_is_uploaded_to_the_event_sent_earlier(http):
    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(201, ACK)],
                 ("PUT", f"/events/{EVENT_ID}/clip"): [FakeResponse(200, {})]})
    emitter = EventEmitter(api())
    emitter.submit_clip(EVENT_ID, {"camera_id": 1}, b"video")  # queued first...
    emitter.submit_event(EVENT_ID, {"camera_id": 1})            # ...but the alert still goes first
    emitter.close()

    assert [m for m, _, _ in fake.calls] == ["POST", "PUT"]
    assert "data" not in fake.calls[0][2]  # the alert carries no clip
    assert fake.calls[1][2]["data"] == b"video"


def test_clip_for_a_buffered_event_joins_it_in_the_buffer(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    emitter = EventEmitter(api(), buffer)
    http({("POST", f"/events/{EVENT_ID}"): [requests.ConnectionError("down")]})
    emitter.emit(EVENT_ID, {"camera_id": 1})

    fake = http({})
    assert emitter.attach_clip(EVENT_ID, {"camera_id": 1}, b"video") is False
    assert fake.calls == []                                   # not tried while its event waits
    [item] = buffer.pending()
    assert item.load() == ({"camera_id": 1}, b"video")


def test_clip_upload_failure_buffers_event_and_clip_for_replay(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    emitter = EventEmitter(api(), buffer)
    http({("PUT", "/clip"): [requests.ConnectionError("down")]})
    assert emitter.attach_clip(EVENT_ID, {"camera_id": 1}, b"video") is False

    fake = http({("POST", f"/events/{EVENT_ID}"): [FakeResponse(200, {**ACK, "created": False})],
                 ("PUT", "/clip"): [FakeResponse(200, {})]})
    assert emitter.flush() == 1
    assert [m for m, _, _ in fake.calls] == ["POST", "PUT"]   # known event, then its clip
    assert fake.calls[1][2]["data"] == b"video"
