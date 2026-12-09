import json

import requests

from data import Frame, Obj
from eventemitter import EventEmitter
from EventManager import EventManager


class FakeResponse:
    def __init__(self, status=200):
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"status {self.status}")


# --- EventEmitter ----------------------------------------------------------

def test_emit_posts_metadata_and_clip(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append((url, kw)) or FakeResponse())
    monkeypatch.setenv("token", "secret")

    EventEmitter("http://test/events").emit({"type": "person"}, b"video")

    url, kw = calls[0]
    assert url == "http://test/events"
    assert json.loads(kw["data"]["metadata"]) == {"type": "person"}
    assert kw["files"]["clip"] == ("clip.mp4", b"video", "video/mp4")
    assert kw["headers"]["x-api-token"] == "secret"


def test_emit_without_clip_sends_no_files(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append(kw) or FakeResponse())

    EventEmitter("http://test").emit({"a": 1})

    assert calls[0]["files"] is None


def test_emit_swallows_http_errors(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kw: FakeResponse(500))
    EventEmitter("http://test").emit({"a": 1})  # must not raise


def test_emit_swallows_connection_errors(monkeypatch):
    def boom(url, **kw):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", boom)
    EventEmitter("http://test").emit({"a": 1})  # must not raise


# --- EventManager ----------------------------------------------------------

class FakeFrameBuffer:
    fps = 24

    def get_clip(self, detections):
        return b"clip", detections


class FakeEmitter:
    def __init__(self):
        self.sent = None

    def emit(self, data, clip):
        self.sent = (data, clip)


def test_event_detection_builds_payload():
    emitter = FakeEmitter()
    detections = [
        Frame(5, None, [Obj(0, 0, 1, 1, 0)]),
        Frame(6, None, []),
        Frame(9, None, [Obj(2, 2, 3, 3, 0)]),
    ]

    EventManager(FakeFrameBuffer(), emitter).event_detection(detections)

    data, clip = emitter.sent
    assert clip == b"clip"
    assert data["type"] == "person"
    assert data["start_frame"] == 5
    assert data["end_frame"] == 9
    assert data["fps"] == 24
    assert [f["id"] for f in data["frames"]] == [5, 6, 9]
    json.dumps(data)  # payload must be JSON-serialisable


def test_event_failure_is_logged_not_raised(caplog):

    class BrokenBuffer:
        def get_clip(self, detections):
            raise IndexError("deque index out of range")

    em = EventManager(BrokenBuffer(), eventemitter=None)
    em.event_detection([Frame(3, None, []), Frame(9, None, [])])  # must not raise

    assert "frames 3-9 failed" in caplog.text
