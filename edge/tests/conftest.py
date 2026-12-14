import io
import sys
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import requests

# Make edge/src importable no matter which folder pytest is started from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import Frame, Obj  # noqa: E402


class FakeRecognizer:
    """Stands in for Recognize so tests don't need the YOLO model or a GPU.
    Counts every call: recording and encoding must never run inference again."""

    def __init__(self):
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        return []

    def run_async(self, frames):
        self.calls += len(frames)
        return [Frame(f.id, f.image, [Obj(1, 1, 5, 5, 0)]) for f in frames]


@pytest.fixture
def recognizer():
    return FakeRecognizer()


def make_image(value=0, h=48, w=64):
    """Solid-colour BGR image."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def make_jpeg(value=0, h=48, w=64):
    return cv2.imencode(".jpg", make_image(value, h, w))[1].tobytes()


def make_mp4(frames=3, h=48, w=64):
    """A small valid H.264 MP4 (what the encoder produces)."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("h264", rate=10)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for i in range(frames):
            for packet in stream.encode(av.VideoFrame.from_ndarray(make_image(i * 40, h, w), format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


@pytest.fixture(scope="session")
def mp4():
    return make_mp4()


class FakeClock:
    """Controllable wall clock for due times; never sleeps."""

    def __init__(self, now=1_700_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body if body is not None else {}
        self.headers = headers or {}

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}", response=self)


class FakeHttp:
    """Replaces requests.request. ``replies`` maps (method, url-suffix) to a list of
    responses, exceptions or callables (called with the request), handed out in
    order; the last one repeats. ``gates`` maps the same keys to a threading.Event
    the request waits on (a blocked server), with ``entered`` set on arrival."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []
        self.gates = {}
        self.entered = {}
        self.lock = threading.Lock()

    def block(self, key):
        self.gates[key] = threading.Event()
        self.entered[key] = threading.Event()
        return self.gates[key]

    def __call__(self, method, url, **kw):
        if hasattr(kw.get("data"), "read"):
            kw["data"] = kw["data"].read()  # a streamed body, consumed as the server would
        with self.lock:
            self.calls.append((method, url, kw))
        for key, queue in self.replies.items():
            m, suffix = key
            if m == method and url.endswith(suffix):
                if key in self.gates:
                    self.entered[key].set()
                    if not self.gates[key].wait(5):
                        raise requests.Timeout("blocked request")
                with self.lock:
                    reply = queue.pop(0) if len(queue) > 1 else queue[0]
                if callable(reply) and not isinstance(reply, FakeResponse):
                    reply = reply(method, url, kw)
                if isinstance(reply, Exception):
                    raise reply
                return reply
        raise AssertionError(f"unexpected {method} {url}")

    def methods(self):
        return [m for m, _, _ in self.calls]


@pytest.fixture
def http(monkeypatch):
    def install(replies):
        import eventemitter
        fake = FakeHttp(replies)
        monkeypatch.setattr(requests, "request", fake)
        monkeypatch.setattr(eventemitter.time, "sleep", lambda s: None)  # heartbeat retries
        return fake
    return install


KEY = "edge-secret"
UPLOAD = "/api/v1/edge/events/{}/clip"


def event_ack(uid, created=True, has_clip=False, **extra):
    return {"id": str(uid), "created": created, "has_snapshot": True, "has_clip": has_clip,
            "clip_upload_url": UPLOAD.format(uid), **extra}


class FakeApi:
    """In-memory emulation of the API's idempotent edge endpoints."""

    def __init__(self):
        self.events = {}  # uid -> {"body": ..., "clip": bytes | None}
        self.created = []

    def post(self, method, url, kw):
        uid = url.rsplit("/", 1)[1]
        created = uid not in self.events
        if created:
            self.events[uid] = {"body": kw["json"], "clip": None}
            self.created.append(uid)
        return FakeResponse(201 if created else 200,
                            event_ack(uid, created, self.events[uid]["clip"] is not None))

    def put(self, method, url, kw):
        uid = url.rsplit("/", 2)[1]
        if uid not in self.events:
            return FakeResponse(404, {"detail": "Event not found"})
        self.events[uid]["clip"] = kw["data"]
        return FakeResponse(200, {"id": uid, "size_bytes": len(kw["data"])})

    def replies(self):
        return {("PUT", "/clip"): [self.put], ("POST", ""): [self.post]}


def settle(buffer, emitter, manager=None, clock=None, rounds=200):
    """Run every lane on this thread until nothing is left to do (time jumps over backoffs)."""
    for _ in range(rounds):
        progressed = False
        if manager is not None:
            progressed |= bool(manager.process_queue())
            progressed |= manager.encode_once()
        progressed |= emitter.run_once("alerts")
        progressed |= emitter.run_once("clips")
        if not progressed:
            ops = ("post", "reconcile", "put") + (("encode",) if manager is not None else ())
            due = buffer.next_due(ops)
            if due is None or clock is None:
                return
            clock.now = max(clock.now, due)
    raise AssertionError("pipeline did not settle")
