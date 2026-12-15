"""Durable two-phase store: P0-02 (no lost clip), P0-03 (restart at every transition),
legacy migration, corrupt entries and budgets. Real files, no sleeps, no network."""
import json
import os
import threading
import uuid

import pytest

from conftest import KEY, FakeApi, FakeResponse, event_ack, make_jpeg, settle
from eventbuffer import MANIFEST, SLOT, EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager

BODY = {"camera_id": 1, "detected_at": "2023-11-14T22:13:20+00:00", "confidence": 0.8,
        "bbox": None, "zone_id": None, "config_version": 1}


def new_buffer(path, clock, **kw):
    return EventBuffer(path, clock=clock, **kw)


def emitter(buffer, clock):
    return EventEmitter(EdgeApi("http://proxy", KEY), buffer, clock=clock, rand=lambda: 1.0)


def manager(buffer, clock, encoder=None):
    return EventManager(buffer, None, clock=clock, encoder=encoder)


def recorded(buffer, uid, frames=2, close=True):
    buffer.begin(uid, BODY, make_jpeg(1))
    for i in range(frames):
        buffer.append(uid, i, make_jpeg(i))
    if close:
        buffer.close(uid)


def ok(uid, has_clip=False, created=True):
    return FakeResponse(201 if created else 200, event_ack(uid, created, has_clip))


# --- P0-02: the result of a read without clip never loses the clip --------------

def test_post_without_clip_then_clip_ready_before_ack(tmp_path, clock, mp4):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid)
    post = buffer.reserve("post")             # the POST "reads" a record without clip...
    encode = buffer.reserve("encode")         # ...meanwhile the encoder finishes
    assert buffer.publish(encode, mp4)
    assert buffer.complete(post, event_ack(uid))  # ...then the ack (has_clip=false) arrives
    state = buffer.state(uid)
    assert (state["alert"], state["recording"], state["upload"]) == ("confirmed", "ready", "pending")
    assert buffer.ids() == [uid]


def test_ack_before_clip_ready_inverse_order(tmp_path, clock, mp4):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid)
    encode = buffer.reserve("encode")
    post = buffer.reserve("post")
    assert buffer.complete(post, event_ack(uid))
    assert buffer.state(uid)["upload"] == "waiting"   # nothing deleted while encoding
    assert buffer.publish(encode, mp4)
    assert buffer.state(uid)["upload"] == "pending"
    assert buffer.ids() == [uid]


def test_ack_without_clip_never_releases_an_open_recording(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid, close=False)
    assert buffer.complete(buffer.reserve("post"), event_ack(uid, has_clip=True))
    assert buffer.ids() == [uid]                      # still recording: kept
    assert buffer.append(uid, 5, make_jpeg(5))
    buffer.close(uid)
    assert buffer.ids() == [] and not (tmp_path / str(uid)).exists()  # server had it: released


def test_two_consumers_never_send_the_same_operation_twice(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid)
    first = buffer.reserve("post")
    assert first is not None and buffer.reserve("post") is None
    assert buffer.reserve("encode") is not None       # other dimensions still progress
    stale = first
    assert buffer.complete(first, event_ack(uid))
    assert buffer.complete(stale, event_ack(uid)) is False  # a lease is applied once


def test_two_dispatchers_one_post_per_uuid(http, tmp_path, clock, mp4):
    server = FakeApi()
    fake = http(server.replies())
    buffer = new_buffer(tmp_path, clock)
    ids = [uuid.uuid4() for _ in range(6)]
    for uid in ids:
        recorded(buffer, uid)
    a, b = emitter(buffer, clock), emitter(buffer, clock)
    barrier = threading.Barrier(2)

    def drain(e):
        barrier.wait()
        while e.run_once("alerts"):
            pass

    threads = [threading.Thread(target=drain, args=(e,)) for e in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sorted(server.created) == sorted(map(str, ids))
    assert fake.methods().count("POST") == len(ids)


# --- P0-03: restart after every transition -----------------------------------------

def crash_after(step, buffer, uid, clock, mp4, http):
    """Drive one event to ``step`` and abandon the process state there."""
    server = FakeApi()
    http(server.replies())
    e = emitter(buffer, clock)
    buffer.begin(uid, BODY, make_jpeg(1))
    buffer.append(uid, 0, make_jpeg(0))  # candidate frames go with the alert
    if step == "accepted":
        return server
    if step == "post_in_flight":
        buffer.reserve("post")
        server.post("POST", f"/events/{uid}", {"json": BODY})  # the request reached the API
        return server
    e.run_once("alerts")
    if step == "acknowledged":
        return server
    buffer.append(uid, 1, make_jpeg(1))
    if step == "recording":
        return server
    buffer.append(uid, 2, make_jpeg(2))
    buffer.close(uid)
    if step == "closed":
        return server
    job = buffer.reserve("encode")
    if step == "encoding":
        return server
    buffer.publish(job, mp4)
    if step == "ready":
        return server
    buffer.reserve("put")
    if step == "put_in_flight":
        server.put("PUT", f"/api/v1/edge/events/{uid}/clip", {"data": mp4})  # stored, ack lost
        return server
    raise ValueError(step)


STEPS = ["accepted", "post_in_flight", "acknowledged", "recording", "closed", "encoding", "ready",
         "put_in_flight"]


@pytest.mark.parametrize("step", STEPS)
def test_restart_at_each_transition_recovers_without_duplicates(http, tmp_path, clock, mp4, step):
    uid = uuid.uuid4()
    server = crash_after(step, new_buffer(tmp_path, clock), uid, clock, mp4, http)
    fake = http(server.replies())

    buffer = new_buffer(tmp_path, clock)  # restart
    settle(buffer, emitter(buffer, clock), manager(buffer, clock), clock)

    assert server.created == [str(uid)]           # one logical event
    assert server.events[str(uid)]["clip"] is not None
    assert len(buffer) == 0 and not (tmp_path / "failed").exists()
    if step == "put_in_flight":                    # ambiguous PUT: has_clip asked first
        assert fake.methods() == ["POST"]
    if step == "recording":                         # sealed by the restart: partial evidence
        assert not (tmp_path / "corrupt").exists()


def test_restart_marks_an_interrupted_recording_partial(http, tmp_path, clock, mp4):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid, close=False)
    buffer = new_buffer(tmp_path, clock)
    state = buffer.state(uid)
    assert state["interrupted"] and state["recording"] == "closed"
    assert manager(buffer, clock).encode_once()
    assert buffer.state(uid)["recording"] == "partial"


def test_restart_without_any_evidence_keeps_the_alert(http, tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uid, BODY)
    buffer = new_buffer(tmp_path, clock)
    state = buffer.state(uid)
    assert state["alert"] == "pending" and state["recording"] == "terminal_failure"
    server = FakeApi()
    http(server.replies())
    settle(buffer, emitter(buffer, clock), clock=clock)
    assert server.created == [str(uid)]
    assert len(list((tmp_path / "failed").iterdir())) == 1  # loss recorded for diagnosis


def test_restart_during_cleanup_and_half_written_files(tmp_path, clock, mp4):
    uid, other = uuid.uuid4(), uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid)
    recorded(buffer, other)
    (tmp_path / str(uid) / (MANIFEST + ".tmp")).write_bytes(b"{half")
    (tmp_path / str(uid) / "frame-00000000000000000009.jpg.tmp").write_bytes(b"\xff")
    tomb = tmp_path / (".done-" + uuid.uuid4().hex)
    (tmp_path / str(other)).rename(tomb)  # crash between tombstone rename and rmtree

    buffer = new_buffer(tmp_path, clock)
    assert buffer.ids() == [uid]
    assert not tomb.exists()
    assert not list((tmp_path / str(uid)).glob("*.tmp"))


def test_staging_directory_is_promoted_or_isolated(tmp_path, clock):
    uid, broken = uuid.uuid4(), uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uid, BODY)
    (tmp_path / str(uid)).rename(tmp_path / f".new-{uid}")  # crash before the final rename
    (tmp_path / f".new-{broken}").mkdir()                    # crash before the manifest
    buffer = new_buffer(tmp_path, clock)
    assert buffer.ids() == [uid]
    assert len(list((tmp_path / "corrupt").iterdir())) == 1


def test_corrupt_entries_are_isolated_without_blocking_the_rest(tmp_path, clock):
    good, bad, worse = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    for uid in (good, bad, worse):
        buffer.begin(uid, BODY)
    (tmp_path / str(bad) / MANIFEST).write_text("{not json")
    state = json.loads((tmp_path / str(worse) / MANIFEST).read_text())
    state["alert"] = "teleported"
    (tmp_path / str(worse) / MANIFEST).write_text(json.dumps(state))
    (tmp_path / "not-a-uuid").mkdir()
    (tmp_path / ".someone-elses").mkdir()       # unknown hidden dirs are never deleted
    (tmp_path / ".someone-elses" / "keep").write_text("x")

    buffer = new_buffer(tmp_path, clock)
    assert buffer.ids() == [good]
    assert len(list((tmp_path / "corrupt").iterdir())) == 3
    assert (tmp_path / ".someone-elses" / "keep").exists()


def test_corrupt_snapshot_is_dropped_not_the_alert(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uid, BODY, make_jpeg(1))
    (tmp_path / str(uid) / "snapshot.jpg").write_bytes(b"tampered")
    buffer = new_buffer(tmp_path, clock)
    assert buffer.reserve("post").payload()["snapshot_base64"] is None


def test_persisted_ack_must_match_uuid(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uid, BODY)
    buffer.complete(buffer.reserve("post"), event_ack(uid))
    state = json.loads((tmp_path / str(uid) / MANIFEST).read_text())
    state["acks"]["post"]["id"] = str(uuid.uuid4())
    (tmp_path / str(uid) / MANIFEST).write_text(json.dumps(state))
    assert new_buffer(tmp_path, clock).ids() == []


# --- legacy layout: ``{time_ns:020d}_{uuid}/event.json`` [+ clip.mp4] ----------------

def legacy(tmp_path, uid, body, clip=None, stamp=1_700_000_000_000_000_000, hidden=False):
    path = tmp_path / f"{'.' if hidden else ''}{stamp:020d}_{uid}"
    path.mkdir()
    (path / "event.json").write_text(json.dumps(body) if isinstance(body, dict) else body)
    if clip is not None:
        (path / "clip.mp4").write_bytes(clip)
    return path


def test_legacy_entries_are_imported_once(http, tmp_path, clock, mp4):
    with_clip, without, dup = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    import base64
    snap = base64.b64encode(make_jpeg(2)).decode()
    legacy(tmp_path, with_clip, {**BODY, "snapshot_base64": snap}, mp4, stamp=1)
    legacy(tmp_path, without, BODY, stamp=2)
    legacy(tmp_path, dup, BODY, mp4, stamp=3)
    legacy(tmp_path, dup, BODY, mp4, stamp=4)          # same UUID twice: deduplicated
    legacy(tmp_path, uuid.uuid4(), "{broken", stamp=5)  # isolated
    legacy(tmp_path, uuid.uuid4(), BODY, b"not an mp4", stamp=6, hidden=True)  # cut-short write

    buffer = new_buffer(tmp_path, clock)
    assert buffer.ids()[:3] == [with_clip, without, dup]
    assert len(buffer) == 3
    assert buffer.state(with_clip)["recording"] == "ready"
    assert buffer.state(without)["recording"] == "terminal_failure"
    assert len(list((tmp_path / "corrupt").iterdir())) == 2
    assert not list(tmp_path.glob("*_*"))

    server = FakeApi()
    http(server.replies())
    settle(buffer, emitter(buffer, clock), clock=clock)
    assert sorted(server.created) == sorted(map(str, (with_clip, without, dup)))
    assert server.events[str(with_clip)]["body"]["snapshot_base64"] == snap
    assert server.events[str(with_clip)]["clip"] == mp4


def test_restart_during_migration_does_not_duplicate(tmp_path, clock, mp4):
    uid = uuid.uuid4()
    old = legacy(tmp_path, uid, BODY, mp4)
    backup = tmp_path.parent / "copy"
    import shutil
    shutil.copytree(old, backup)
    new_buffer(tmp_path, clock)                  # migrates and removes the legacy dir...
    shutil.copytree(backup, old)                 # ...as if the crash came before its removal
    buffer = new_buffer(tmp_path, clock)
    assert buffer.ids() == [uid] and not old.exists()


def test_legacy_conflicting_with_existing_uuid_is_isolated(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uid, BODY)
    legacy(tmp_path, uid, {**BODY, "confidence": 0.1})
    buffer = new_buffer(tmp_path, clock)
    assert buffer.state(uid)["body"]["confidence"] == 0.8
    assert len(list((tmp_path / "corrupt").iterdir())) == 1


def test_legacy_kept_when_buffer_is_full(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock, max_events=1)
    buffer.begin(uuid.uuid4(), BODY)
    old = legacy(tmp_path, uuid.uuid4(), BODY)
    new_buffer(tmp_path, clock, max_events=1)
    assert old.exists()


# --- budgets ----------------------------------------------------------------------------

def test_full_buffer_evicts_pending_clip_for_a_new_alert(tmp_path, clock):
    first, second, third = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    buffer = new_buffer(tmp_path, clock, max_events=2)
    recorded(buffer, first)
    buffer.complete(buffer.reserve("post", first), event_ack(first))  # clip still pending
    recorded(buffer, second)
    assert buffer.begin(third, BODY)
    assert set(buffer.ids()) == {second, third}
    assert buffer.stats["evicted"] == 1
    assert len(list((tmp_path / "failed").iterdir())) == 1


def test_full_buffer_rejects_and_counts_when_nothing_can_be_evicted(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock, max_events=1)
    buffer.begin(uuid.uuid4(), BODY)  # alert not yet delivered: never evicted
    with pytest.raises(BufferError):
        buffer.begin(uuid.uuid4(), BODY)
    assert buffer.stats["rejected_alerts"] == 1


def test_byte_budget_reserves_room_for_alerts(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock, max_events=4, max_bytes=20 * SLOT)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    big = os.urandom(10 * SLOT)
    assert buffer.append(uid, 0, big)
    with pytest.raises(BufferError):
        buffer.append(uid, 1, big)              # evidence may not eat the alert reserve
    assert buffer.stats["dropped_frames"] == 1
    assert buffer.begin(uuid.uuid4(), BODY)     # a new alert still fits
    assert buffer.begin(uuid.uuid4(), BODY, make_jpeg(1))


def test_oversized_snapshot_is_omitted(tmp_path, clock):
    import eventbuffer
    buffer = new_buffer(tmp_path, clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY, b"x" * (eventbuffer.SNAPSHOT_LIMIT + 1))
    assert buffer.state(uid)["snapshot"] is None


def test_failure_archive_is_bounded(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock, archive_max=2)
    for _ in range(4):
        uid = uuid.uuid4()
        buffer.begin(uid, BODY)
        buffer.close(uid)
        buffer.complete(buffer.reserve("post"), error="HTTP 422")
    assert len(list((tmp_path / "failed").iterdir())) == 2
    assert len(buffer) == 0


def test_rejected_alert_stops_recording_and_is_archived_on_close(tmp_path, clock):
    uid = uuid.uuid4()
    buffer = new_buffer(tmp_path, clock)
    recorded(buffer, uid, close=False)
    buffer.complete(buffer.reserve("post"), error="HTTP 422")
    assert buffer.ids() == [uid]                  # the recorder still owns the session
    assert buffer.append(uid, 9, make_jpeg()) is False
    buffer.close(uid)
    assert buffer.ids() == [] and len(list((tmp_path / "failed").iterdir())) == 1
    assert buffer.metrics()["entries"] == 0


def test_metrics_report_the_backlog(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock)
    buffer.begin(uuid.uuid4(), BODY)
    clock.advance(30)
    metrics = buffer.metrics()
    assert metrics["pending_alerts"] == 1 and metrics["oldest_pending_alert_s"] == 30
    assert metrics["bytes"] >= 2 * SLOT


def test_append_never_exposes_reserved_bytes_to_another_alert(tmp_path, clock, monkeypatch):
    buffer = new_buffer(tmp_path, clock, max_bytes=4 * SLOT)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    lock = buffer._lock
    observed = []

    class ObserveRelease:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()
            # Simulate another producer at the first unlock after the reservation ends.
            if not buffer._reserved and not observed:
                observed.append(buffer._used(margins=False))
                with pytest.raises(BufferError):
                    buffer.begin(uuid.uuid4(), BODY)

    monkeypatch.setattr(buffer, "_lock", ObserveRelease())
    assert buffer.append(uid, 0, b"x" * SLOT)
    assert observed == [3 * SLOT]
    assert buffer.used_bytes() <= buffer.max_bytes


def test_snapshot_retry_during_append_counts_the_frame_once(tmp_path, clock, monkeypatch):
    import eventbuffer

    buffer = new_buffer(tmp_path, clock, max_bytes=4 * SLOT)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY, b"photo")
    post = buffer.reserve("post")
    write = eventbuffer.atomic_write

    def write_then_retry(path, *args, **kwargs):
        write(path, *args, **kwargs)
        if path == buffer.frame_path(uid, 0):
            assert buffer.complete(post, error="HTTP 413", retry_at=clock(), omit_snapshot=True)

    monkeypatch.setattr(eventbuffer, "atomic_write", write_then_retry)
    frame = b"x" * (SLOT + 100)
    assert buffer.append(uid, 0, frame)
    assert buffer.state(uid)["bytes"] == len(frame)
    assert buffer.used_bytes() <= buffer.max_bytes


def test_index_failure_keeps_persisted_jpeg_in_budget(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    (tmp_path / str(uid) / "frames.jsonl").mkdir()
    jpeg = make_jpeg()
    with pytest.raises(IsADirectoryError):
        buffer.append(uid, 0, jpeg, {"t": 0.0})
    assert buffer.frame_path(uid, 0).read_bytes() == jpeg
    assert buffer._reserved == 0
    assert buffer.state(uid)["bytes"] >= len(jpeg)


def test_tampered_snapshot_cannot_free_another_frames_bytes(tmp_path, clock):
    buffer = new_buffer(tmp_path, clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY, b"photo")
    jpeg = make_jpeg()
    buffer.append(uid, 0, jpeg)
    post = buffer.reserve("post")
    (post.path / "snapshot.jpg").write_bytes(b"x" * SLOT)
    assert buffer.complete(post, error="invalid snapshot", retry_at=clock(), omit_snapshot=True)
    assert buffer.state(uid)["bytes"] >= len(jpeg)
    assert buffer.reserve("post").payload()["snapshot_base64"] is None
