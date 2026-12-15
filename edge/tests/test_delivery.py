"""Dispatcher behaviour: failure classes (P1-09), independent phases (P0-04) and
bounded shutdown (P2-04). Synchronous ``run_once`` where possible; the threaded
tests only wait on events that the test itself releases."""
import logging
import shutil
import threading
import time
import uuid

import pytest
import requests

from conftest import KEY, FakeApi, FakeResponse, event_ack, make_image, make_jpeg, settle
from data import Frame
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter, retry_after
from EventManager import EventManager

BODY = {"camera_id": 1, "detected_at": "2023-11-14T22:13:20+00:00", "confidence": 0.8,
        "bbox": None, "zone_id": None, "config_version": 1}
UID = uuid.UUID("12345678-1234-5678-1234-567812345678")
POST = ("POST", f"/events/{UID}")
PUT = ("PUT", f"/events/{UID}/clip")


@pytest.fixture
def buffer(tmp_path, clock):
    return EventBuffer(tmp_path, clock=clock)


def make_emitter(buffer, clock, **kw):
    kw.setdefault("rand", lambda: 1.0)
    return EventEmitter(EdgeApi("http://proxy", KEY), buffer, clock=clock, **kw)


def alert(buffer, uid=UID, snapshot=True, close=True):
    """An alert on disk; by default its (one-frame) recording is already sealed."""
    buffer.begin(uid, BODY, make_jpeg(3, 240, 320) if snapshot else None)
    if close:
        buffer.append(uid, 0, make_jpeg())
        buffer.close(uid)


def ready(buffer, mp4, uid=UID, acked=False):
    alert(buffer, uid, close=False)
    buffer.append(uid, 0, make_jpeg())
    buffer.close(uid)
    buffer.publish(buffer.reserve("encode", uid), mp4)
    if acked:
        buffer.complete(buffer.reserve("post", uid), event_ack(uid))


# --- P1-09: POST outcomes -------------------------------------------------------------

@pytest.mark.parametrize("reply", [requests.Timeout("slow"), requests.ConnectionError("down"),
                                   FakeResponse(500), FakeResponse(502), FakeResponse(408), FakeResponse(429)])
def test_post_transient_failures_are_rescheduled_on_disk(http, buffer, clock, tmp_path, reply):
    http({POST: [reply]})
    alert(buffer)
    emitter = make_emitter(buffer, clock)
    assert emitter.run_once("alerts")
    state = buffer.state(UID)
    assert state["alert"] == "pending" and state["due"]["post"] == clock() + 1.0
    assert EventBuffer(tmp_path, clock=clock).state(UID)["due"]["post"] == clock() + 1.0  # survives restart
    assert not emitter.run_once("alerts")  # not before it is due


def test_backoff_is_exponential_bounded_and_jittered(http, buffer, clock):
    http({POST: [FakeResponse(503)]})
    alert(buffer)
    jitter = iter([0.0, 1.0] * 20)
    emitter = make_emitter(buffer, clock, max_backoff_s=8, rand=lambda: next(jitter))
    delays = []
    for _ in range(8):
        before = clock()
        assert emitter.run_once("alerts")
        delays.append(buffer.state(UID)["due"]["post"] - before)
        clock.now = buffer.state(UID)["due"]["post"]
    assert delays == [0.5, 2, 2, 8, 4, 8, 4, 8]


@pytest.mark.parametrize("header, wait", [("120", 120), ("Tue, 14 Nov 2023 23:00:00 GMT", 1_700_002_800 - 1_700_000_000),
                                          ("99999", 3600)])
def test_retry_after_is_respected(http, buffer, clock, header, wait):
    http({POST: [FakeResponse(429, headers={"Retry-After": header})]})
    alert(buffer)
    make_emitter(buffer, clock).run_once("alerts")
    assert buffer.state(UID)["due"]["post"] == pytest.approx(clock() + wait)
    assert retry_after(FakeResponse(503, headers={"Retry-After": "soon"}), 0) is None


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_is_signalled_and_events_kept(http, buffer, clock, status, caplog):
    http({POST: [FakeResponse(status)]})
    alert(buffer)
    emitter = make_emitter(buffer, clock)
    emitter.run_once("alerts")
    assert emitter.auth_failed.is_set() and emitter.stats["auth_failures"] == 1
    state = buffer.state(UID)
    assert state["alert"] == "pending" and state["due"]["post"] >= clock() + 60
    assert "EDGE_API_KEY" in caplog.text and KEY not in caplog.text
    http({POST: [FakeResponse(201, event_ack(UID))]})
    clock.now = state["due"]["post"]
    emitter.run_once("alerts")
    assert not emitter.auth_failed.is_set()


def test_413_shrinks_then_drops_the_snapshot_then_rejects(http, buffer, clock):
    fake = http({POST: [FakeResponse(413)]})
    alert(buffer)
    emitter = make_emitter(buffer, clock)
    sizes = []
    for _ in range(3):
        assert emitter.run_once("alerts")
        snapshot = fake.calls[-1][2]["json"]["snapshot_base64"]
        sizes.append(len(snapshot) if snapshot else 0)
    assert sizes[0] > sizes[1] > 0 and sizes[2] == 0
    assert buffer.state(UID) is None and emitter.stats["rejected"] == 1


@pytest.mark.parametrize("status", [400, 404, 409, 415, 422])
def test_schema_rejections_are_isolated_and_do_not_block_the_queue(http, buffer, clock, tmp_path, status):
    other = uuid.uuid4()
    server = FakeApi()
    http({POST: [FakeResponse(status, {"detail": "bad camera"})], **server.replies()})
    alert(buffer)
    alert(buffer, other)
    emitter = make_emitter(buffer, clock)
    settle(buffer, emitter, clock=clock)
    assert server.created == [str(other)]
    failed = list((tmp_path / "failed").iterdir())
    assert len(failed) == 1 and failed[0].name.endswith(str(UID))


@pytest.mark.parametrize("ack", [
    {**event_ack(UID), "id": str(uuid.uuid4())},                                  # other UUID
    {**event_ack(UID), "clip_upload_url": "https://evil.example/api/v1/edge/events/x/clip"},
    {**event_ack(UID), "clip_upload_url": "//evil.example" + f"/api/v1/edge/events/{UID}/clip"},
    {**event_ack(UID), "has_clip": "no"},
    {"detail": "ok"},
    ValueError("not json"),
])
def test_invalid_acknowledgement_is_never_marked_delivered(http, buffer, clock, ack):
    http({POST: [FakeResponse(201, ack)]})
    alert(buffer)
    emitter = make_emitter(buffer, clock, max_invalid_acks=2)
    emitter.run_once("alerts")
    assert buffer.state(UID)["alert"] == "pending" and emitter.stats["invalid_acks"] == 1
    clock.now = buffer.state(UID)["due"]["post"]
    emitter.run_once("alerts")
    assert buffer.state(UID) is None and emitter.stats["delivered"] == 0  # bounded, then archived


# --- P1-09: PUT outcomes --------------------------------------------------------------

@pytest.mark.parametrize("failure", [requests.Timeout("lost"), FakeResponse(503), FakeResponse(429),
                                     FakeResponse(200, {"id": str(UID), "size_bytes": 1})])
def test_ambiguous_put_is_reconciled_through_has_clip(http, buffer, clock, mp4, failure):
    fake = http({PUT: [failure], POST: [FakeResponse(200, event_ack(UID, False, has_clip=True))]})
    ready(buffer, mp4, acked=True)
    emitter = make_emitter(buffer, clock)
    assert emitter.run_once("clips")
    assert buffer.state(UID)["upload"] == "reconciling"
    settle(buffer, emitter, clock=clock)
    assert fake.methods() == ["PUT", "POST"]  # asked first, no blind second PUT
    assert buffer.state(UID) is None


def test_ambiguous_put_not_stored_is_uploaded_again(http, buffer, clock, mp4):
    fake = http({PUT: [requests.ConnectionError("reset"), FakeResponse(200, {"id": str(UID), "size_bytes": len(mp4)})],
                 POST: [FakeResponse(200, event_ack(UID, False))]})
    ready(buffer, mp4, acked=True)
    settle(buffer, make_emitter(buffer, clock), clock=clock)
    assert fake.methods() == ["PUT", "POST", "PUT"]
    assert buffer.state(UID) is None


def test_put_404_repeats_the_idempotent_post(http, buffer, clock, mp4):
    server = FakeApi()
    fake = http({PUT: [FakeResponse(404), server.put], POST: [server.post]})
    ready(buffer, mp4, acked=True)
    settle(buffer, make_emitter(buffer, clock), clock=clock)
    assert fake.methods() == ["PUT", "POST", "PUT"]
    assert server.events[str(UID)]["clip"] == mp4


def test_put_413_reencodes_smaller_with_a_limit(http, buffer, clock, mp4):
    fake = http({PUT: [FakeResponse(413)]})
    ready(buffer, mp4, acked=True)
    emitter = make_emitter(buffer, clock, max_reencodes=1)
    manager = EventManager(buffer, None, clock=clock)
    assert emitter.run_once("clips")
    state = buffer.state(UID)
    assert (state["recording"], state["upload"], state["quality"]) == ("closed", "waiting", 1)
    assert manager.encode_once()
    assert buffer.state(UID)["upload"] == "pending"
    sizes = [len(fake.calls[0][2]["data"])]
    assert emitter.run_once("clips")
    sizes.append(len(fake.calls[1][2]["data"]))
    assert sizes[1] < sizes[0]
    assert buffer.state(UID) is None and emitter.stats["rejected"] == 1  # limit reached: archived


@pytest.mark.parametrize("status", [415, 422])
def test_put_schema_rejection_keeps_the_alert_and_archives_the_clip(http, buffer, clock, mp4, tmp_path, status):
    http({PUT: [FakeResponse(status)]})
    ready(buffer, mp4, acked=True)
    make_emitter(buffer, clock).run_once("clips")
    assert buffer.state(UID) is None
    assert len(list((tmp_path / "failed").iterdir())) == 1


def test_secrets_never_reach_the_logs(http, buffer, clock, mp4, caplog):
    caplog.set_level(logging.DEBUG)
    http({PUT: [requests.ConnectionError(f"http://proxy/x?key={KEY}")], POST: [FakeResponse(401)]})
    ready(buffer, mp4, acked=True)
    emitter = make_emitter(buffer, clock)
    emitter.run_once("clips")
    emitter.run_once("clips")
    assert KEY not in caplog.text and "proxy/x" not in caplog.text


# --- P0-04: phases are independent ------------------------------------------------------

class GatedEncoder:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, frames, out, **kw):
        self.entered.set()
        self.release.wait(5)
        raise RuntimeError("encoder stopped")


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        threading.Event().wait(0.005)


@pytest.mark.parametrize("reject_second", [False, True])
def test_slow_alert_does_not_hold_closed_sessions_at_admission_limit(buffer, monkeypatch, reject_second):
    entered, release = threading.Event(), threading.Event()
    begin = buffer.begin_when_available

    def blocked_begin(uid, *args, **kwargs):
        if uid == second.uid:
            entered.set()
            release.wait(5)
            if reject_second:
                raise BufferError("event capacity exceeded")
        return begin(uid, *args, **kwargs)

    monkeypatch.setattr(buffer, "begin_when_available", blocked_begin)
    encoder = GatedEncoder()
    manager = EventManager(buffer, None, max_pending_sessions=2, encoder=encoder)
    hit = Frame(0, make_image(), [_box()], ts=time.time())
    first = manager.confirm(1, None, [hit])
    manager.finish(first)
    second = manager.confirm(2, None, [hit])
    manager.finish(second)
    manager.start()
    try:
        assert entered.wait(2)
        wait_until(lambda: manager.metrics()["pending_sessions"] == 1, timeout=2)
        assert buffer.state(first.uid)["frames"] == 1
        assert not second.accepted.is_set() and manager.metrics()["queued_frames"] == 1
        third = manager.confirm(3, None, [hit])
        manager.finish(third)
        assert not third.rejected and manager.metrics()["pending_sessions"] == 2
        release.set()
        wait_until(lambda: manager.metrics()["pending_sessions"] == 0)
        assert manager.metrics()["peak_pending_sessions"] == 2
        assert second.rejected == reject_second
        expected = [first, third] if reject_second else [first, second, third]
        assert set(buffer.ids()) == {session.uid for session in expected}
        for session in expected:
            assert session.accepted.is_set() and buffer.state(session.uid)["frames"] == 1
        assert manager.stats["lost_alerts"] == int(reject_second)
        assert manager.stats["dropped_frames"] == 0
    finally:
        release.set()
        encoder.release.set()
        assert manager.stop(timeout=5)


def test_full_store_can_close_an_older_recording_behind_a_waiting_alert(tmp_path, monkeypatch):
    buffer = EventBuffer(tmp_path, max_events=1)
    manager = EventManager(buffer, None)
    hit = Frame(0, make_image(), [_box()], ts=time.time())
    waiting = threading.Event()
    begin = buffer.begin_when_available

    def observe_begin(*args, **kwargs):
        waiting.set()
        return begin(*args, **kwargs)

    manager.start()
    try:
        first = manager.confirm(1, None, [hit])
        assert first.accepted.wait(2)
        assert buffer.complete(buffer.reserve("post"), event_ack(str(first.uid), has_clip=True))
        monkeypatch.setattr(buffer, "begin_when_available", observe_begin)
        second = manager.confirm(2, None, [hit])
        assert waiting.wait(2)
        # The second frame is queued before the first close. Waiting for its
        # begin in the evidence writer would prevent that close freeing a slot.
        manager.finish(first)
        assert second.accepted.wait(3)
        assert buffer.ids() == [second.uid]
        assert buffer.stats["rejected_alerts"] == manager.stats["lost_alerts"] == 0
        assert buffer.stats["evicted"] == 0
    finally:
        assert manager.stop(timeout=5)


def test_slow_evidence_write_does_not_block_alert_commit(buffer, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    append = buffer.append

    def blocked_append(*args, **kwargs):
        entered.set()
        release.wait(5)
        return append(*args, **kwargs)

    monkeypatch.setattr(buffer, "append", blocked_append)
    manager = EventManager(buffer, None)
    hit = Frame(0, make_image(), [_box()], ts=time.time())
    manager.start()
    try:
        first = manager.confirm(1, None, [hit])
        assert entered.wait(2) and first.accepted.is_set()
        second = manager.confirm(2, None, [hit])
        assert second.accepted.wait(2)
        assert buffer.state(second.uid)["alert"] == "pending"
    finally:
        release.set()
        assert manager.stop(timeout=5)


def test_shutdown_while_evidence_waits_for_begin_releases_pins(buffer, monkeypatch):
    from framebuffer import FrameBuffer

    entered, release = threading.Event(), threading.Event()
    begin = buffer.begin_when_available

    def blocked_begin(*args, **kwargs):
        entered.set()
        release.wait(5)
        return begin(*args, **kwargs)

    monkeypatch.setattr(buffer, "begin_when_available", blocked_begin)
    manager = EventManager(buffer, None)
    fb = FrameBuffer(10, 5, camera_id=1)
    meta = fb.set_frame(make_image())
    frame = fb.get_frame(timeout=1)
    hit = Frame(frame.id, None, [_box()], frame.ts, meta=meta)
    fb.annotate(meta, hit.objs)
    first, second = [manager.confirm(1, fb, [hit]) for _ in range(2)]
    manager.start()
    try:
        assert entered.wait(2)
        assert not manager.stop(timeout=0.1)
        wait_until(lambda: second.rejected)
        assert not first.accepted.is_set() and manager.stats["lost_alerts"] == 1
    finally:
        release.set()
        for thread in manager._threads:
            thread.join(5)
            assert not thread.is_alive()
    assert first.accepted.is_set() and buffer.ids() == [first.uid]
    assert manager.metrics()["queued_bytes"] == manager.metrics()["pending_sessions"] == 0
    assert fb.metrics()["pinned_refs"] == 0


def test_blocked_put_encoder_and_retries_do_not_delay_another_alert(http, tmp_path, mp4):
    buffer = EventBuffer(tmp_path)
    blocked_put, encoding, retrying = UID, uuid.uuid4(), uuid.uuid4()
    server = FakeApi()
    fake = http({POST: [server.post], (("POST", f"/events/{retrying}")): [FakeResponse(503)],
                 PUT: [server.put], ("POST", ""): [server.post]})
    gate = fake.block(PUT)
    ready(buffer, mp4, blocked_put)
    alert(buffer, encoding)
    alert(buffer, retrying)
    encoder = GatedEncoder()
    manager = EventManager(buffer, type("Hb", (), {"config_version": 1})(), encoder=encoder)
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), buffer, idle_s=0.05, backoff_s=60)
    manager.start()
    emitter.start()
    try:
        assert fake.entered[PUT].wait(5) and encoder.entered.wait(5)  # both phases stuck
        wait_until(lambda: buffer.state(retrying)["due"].get("post", 0) > time.time())

        # Inference goes on: a new confirmation returns at once and its POST gets through.
        started = time.monotonic()
        fresh = manager.confirm(1, None, [Frame(0, make_image(), [_box()], ts=time.time())])
        assert time.monotonic() - started < 0.5
        wait_until(lambda: str(fresh.uid) in server.created)
        assert buffer.state(blocked_put)["upload"] == "in_flight"
        assert buffer.state(encoding)["recording"] == "encoding"
    finally:
        gate.set()
        encoder.release.set()
        assert emitter.stop(timeout=5) and manager.stop(timeout=5)


def test_a_hanging_post_does_not_hold_back_other_uuids(http, tmp_path):
    buffer = EventBuffer(tmp_path)
    other = uuid.uuid4()
    server = FakeApi()
    fake = http({POST: [server.post], ("POST", ""): [server.post]})
    gate = fake.block(POST)
    alert(buffer, UID)       # oldest: picked first, then hangs
    alert(buffer, other)
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), buffer, idle_s=0.05)
    emitter.start()
    try:
        assert fake.entered[POST].wait(5)
        wait_until(lambda: str(other) in server.created)
    finally:
        gate.set()
        assert emitter.stop(timeout=5)
    assert sorted(server.created) == sorted([str(UID), str(other)])


def test_new_alerts_overtake_old_uploads_and_uploads_still_progress(http, buffer, clock, mp4):
    server = FakeApi()
    fake = http(server.replies())
    old = uuid.uuid4()
    ready(buffer, mp4, old, acked=True)
    server.post("POST", f"/events/{old}", {"json": BODY})
    alert(buffer, UID)
    emitter = make_emitter(buffer, clock)
    assert emitter.run_once("alerts")  # the alert lane never picks the clip
    assert fake.methods() == ["POST"]
    assert emitter.run_once("clips")   # and the clip lane is not starved by alerts
    assert fake.methods() == ["POST", "PUT"]


def test_equal_priority_work_is_served_oldest_first(http, buffer, clock):
    server = FakeApi()
    fake = http(server.replies())
    ids = [uuid.uuid4() for _ in range(5)]
    for n, uid in enumerate(ids):
        buffer.begin(uid, BODY, created=clock() + n)
    settle(buffer, make_emitter(buffer, clock), clock=clock)
    assert [url.rsplit("/", 1)[1] for _, url, _ in fake.calls] == [str(u) for u in ids]


def _box():
    from data import Obj
    return Obj(5, 5, 20, 20, 0, conf=0.9)


# --- P2-04: coordinated, bounded stop -------------------------------------------------------

def test_stop_is_bounded_with_upload_and_encoder_blocked_and_recovers_offline(http, tmp_path, mp4):
    buffer = EventBuffer(tmp_path)
    encoding = uuid.uuid4()
    fake = http({PUT: [FakeResponse(200, {"id": str(UID), "size_bytes": len(mp4)})],
                 ("POST", ""): [lambda m, url, kw: FakeResponse(200, event_ack(url.rsplit("/", 1)[1], False))]})
    gate = fake.block(PUT)
    ready(buffer, mp4, UID, acked=True)
    alert(buffer, encoding)
    encoder = GatedEncoder()
    manager = EventManager(buffer, None, encoder=encoder)
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), buffer, idle_s=0.05)
    manager.start()
    emitter.start()
    assert fake.entered[PUT].wait(5) and encoder.entered.wait(5)
    queued = manager.confirm(1, None, [Frame(0, make_image(), [_box()], ts=time.time())])

    started = time.monotonic()
    clean = manager.stop(timeout=0.2) & emitter.stop(timeout=0.2)
    elapsed = time.monotonic() - started
    assert not clean and elapsed < 1.5
    assert queued.accepted.is_set()  # the queued alert was persisted during the drain

    # The process dies here: keep its disk state, then let the stuck calls return.
    shutil.copytree(tmp_path, tmp_path.parent / "after-crash", ignore=shutil.ignore_patterns("*.tmp"))
    gate.set()
    encoder.release.set()
    for t in manager._threads + emitter._threads:
        t.join(5)

    # Next start, API offline: nothing in flight is assumed done; everything resumes.
    restarted = EventBuffer(tmp_path.parent / "after-crash")
    assert restarted.state(UID)["upload"] == "reconciling"
    assert restarted.state(encoding)["recording"] == "closed"
    assert restarted.state(queued.uid)["alert"] in ("pending", "confirmed")
    offline = EventEmitter(EdgeApi("http://proxy", KEY), restarted)
    http({("POST", ""): [requests.ConnectionError("offline")]})
    assert offline.run_once("clips") and restarted.state(UID)["upload"] == "reconciling"


# --- whole 1A path, threads and real encoder -------------------------------------------------

def test_worker_to_api_end_to_end(http, tmp_path):
    import av
    import io
    from framebuffer import FrameBuffer
    from worker import Worker
    from test_worker import FakeRtmpServer, ScriptedRecognizer

    server = FakeApi()
    http(server.replies())
    buffer = EventBuffer(tmp_path)
    # Short post-roll so the window seals quickly once the stream goes quiet.
    manager = EventManager(buffer, type("Hb", (), {"config_version": 4})(), post_empty_s=0.3, tick_s=0.02)
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), buffer, idle_s=0.05)
    fb = FrameBuffer(10, 5, camera_id=3)
    recognizer = ScriptedRecognizer()
    recognizer.person_ids.update({1, 2, 5})
    worker = Worker(manager, 3, "rtmp://test", recognizer=recognizer, framebuffer=fb, min_frames=2)
    worker.rtmp_server = FakeRtmpServer()
    manager.start()
    emitter.start()
    try:
        for i in range(7):
            fb.set_frame(make_image(i), fps=10)
            worker.process(fb.get_frame(timeout=1))
            if i == 2:  # confirmed at the second hit: the alert goes out before the episode ends
                wait_until(lambda: len(server.created) == 1)
                assert server.events[server.created[0]]["clip"] is None
        assert worker.stop(timeout=1)  # end of the episode; the window records its post-roll
        wait_until(lambda: server.events[server.created[0]]["clip"] is not None)
        wait_until(lambda: len(buffer) == 0)
    finally:
        assert emitter.stop(timeout=5) and manager.stop(timeout=5)
    body = server.events[server.created[0]]["body"]
    assert body["camera_id"] == 3 and body["config_version"] == 4 and body["snapshot_base64"]
    with av.open(io.BytesIO(server.events[server.created[0]]["clip"])) as container:
        # Preroll (frame 0), hits 1, 2, 5, analysed frames between them and the
        # post-roll (frame 6): every captured frame of the window, none invented.
        assert len(list(container.decode(video=0))) == 7
    # The stream went quiet after the last hit: sealed once, by the idle post-roll.
    assert sum(manager.seals.values()) == 1 and set(manager.seals) <= {"post_empty", "stream_idle"}
