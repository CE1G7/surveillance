"""Regressions of the independent Phase 1 audit: one deterministic test (or a small
group) per finding, named ``test_p0_N_*`` / ``test_p1_N_*`` / ``test_p2_N_*`` after it.
Fake clocks and fake transports throughout; the only threads are the dispatcher of
P1 #6 and the worker loop of P1 #12, both driven by explicit signals."""
import errno
import hashlib
import io
import json
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests

from conftest import KEY, FakeApi, FakeClock, FakeResponse, event_ack, make_image, make_jpeg, settle
from config import ConfigStore
from data import Frame, Obj
from encoder import Encoder
from eventbuffer import MANIFEST, EventBuffer
from eventemitter import EdgeApi, EventEmitter, RedirectRefused
from EventManager import EventManager
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from supervisor import CameraSupervisor
from test_config_reload import FakeWorker, Server, camera
from test_config_reload import config as raw_config
from test_episodes import LEFT, RIGHT, Cam, P
from test_worker import Rig as WorkerRig
from test_worker import ScriptedRecognizer

BODY = {"camera_id": 1, "detected_at": "2023-11-14T22:13:20+00:00", "confidence": 0.8,
        "bbox": None, "zone_id": None, "config_version": 1}
BOX = Obj(8, 8, 40, 40, 0, 0.9)


class Hb:
    config_version = 1


def api():
    return EdgeApi("http://proxy", KEY)


def emitter(buffer, clock, **kw):
    return EventEmitter(api(), buffer, clock=clock, rand=lambda: 1.0, **kw)


def wait_until(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        threading.Event().wait(0.005)
    return predicate()


def legacy(root, uid, body, clip=None, stamp=1_700_000_000_000_000_000):
    path = root / f"{stamp:020d}_{uid}"
    path.mkdir()
    (path / "event.json").write_text(json.dumps(body))
    if clip is not None:
        (path / "clip.mp4").write_bytes(clip)
    return path


class Crash(BaseException):
    """The process dies here (power cut, SIGKILL): nothing after it runs."""


# --- P0 #1: images of two capture sessions of one camera never mix ---------------------------

def test_p0_1_successive_framebuffers_of_one_camera_never_share_a_frame_file(tmp_path):
    mono, wall = FakeClock(1000.0), FakeClock(1_700_000_000.0)
    buffer = EventBuffer(tmp_path / "buffer", clock=wall)
    manager = EventManager(buffer, Hb(), clock=wall, monotonic=mono)
    sessions, buffers = [], []
    for value in (0, 255):  # the first worker films black, the recreated one white
        fb = FrameBuffer(10, 30, camera_id=1, monotonic=mono, clock=wall)
        for i in range(3):
            meta = fb.set_frame(make_image(value))
            frame = fb.get_frame(timeout=0)
            fb.annotate(meta, [BOX])
            if i == 0:
                sessions.append(manager.confirm(1, fb, [Frame(frame.id, None, [BOX], frame.ts, meta=meta)]))
            mono.advance(0.1)
            wall.advance(0.1)
        assert meta.key == (1, 0, 2)                  # epoch and frame ids restarted: same keys
        manager.record_once()
        manager.process_queue()
        buffers.append(fb)
    for frame_id in range(3):
        black = buffer.frame_path(sessions[0].uid, frame_id)
        white = buffer.frame_path(sessions[1].uid, frame_id)
        assert black.stat().st_ino != white.stat().st_ino  # never hard-linked across sessions
        assert cv2.imread(str(black)).mean() < 10 and cv2.imread(str(white)).mean() > 245
    assert buffer.stats["linked_frames"] == 0
    assert buffers[0].capture_id != buffers[1].capture_id
    # A result computed on the first session is never attached to the second one.
    old_meta = sessions[0].window.fb.find((1, 0, 2)).meta
    assert not buffers[1].annotate(old_meta, [BOX])


# --- P0 #2: an interrupted legacy migration never loses the MP4 ------------------------------

@pytest.mark.parametrize("crash_after", ["begin", "close"])
def test_p0_2_crash_during_legacy_migration_keeps_and_delivers_the_clip(http, tmp_path, clock, mp4,
                                                                       monkeypatch, crash_after):
    uid = uuid.uuid4()
    old = legacy(tmp_path, uid, BODY, mp4)
    real = getattr(EventBuffer, crash_after)

    def then_crash(self, *a, **kw):
        real(self, *a, **kw)
        raise Crash(f"power cut right after {crash_after}()")

    monkeypatch.setattr(EventBuffer, crash_after, then_crash)
    with pytest.raises(Crash):
        EventBuffer(tmp_path, clock=clock)
    monkeypatch.setattr(EventBuffer, crash_after, real)
    assert old.exists() and (tmp_path / str(uid) / MANIFEST).exists()  # both copies on disk

    buffer = EventBuffer(tmp_path, clock=clock)                         # restart
    state = buffer.state(uid)
    assert state["recording"] == "ready" and state["clip"]["sha256"] == hashlib.sha256(mp4).hexdigest()
    assert (tmp_path / str(uid) / "clip.mp4").read_bytes() == mp4
    assert not old.exists() and not (tmp_path / "corrupt").exists() and not (tmp_path / "failed").exists()

    server = FakeApi()
    http(server.replies())
    settle(buffer, emitter(buffer, clock), clock=clock)
    assert server.created == [str(uid)] and server.events[str(uid)]["clip"] == mp4
    assert len(buffer) == 0


# --- P0 #3: an I/O error during recovery never sends a valid alert to corrupt/ ----------------

def test_p0_3_enospc_during_recovery_keeps_valid_alerts_intact_and_retries(tmp_path, clock, monkeypatch):
    busy, quiet = uuid.uuid4(), uuid.uuid4()
    buffer = EventBuffer(tmp_path, clock=clock)
    for uid in (busy, quiet):
        buffer.begin(uid, BODY, make_jpeg(1))
        buffer.append(uid, 0, make_jpeg(2), {"t": 0.0})
        buffer.close(uid)
        clock.advance(1)
    assert buffer.reserve("post", busy)        # in flight at the crash: recovery must rewrite it
    before = (tmp_path / str(busy) / MANIFEST).read_bytes()
    quiet_before = (tmp_path / str(quiet) / MANIFEST).read_bytes()
    saves = []

    def enospc(self, path, state):
        saves.append(path.name)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(EventBuffer, "_save", enospc)
    buffer = EventBuffer(tmp_path, clock=clock)  # restart on a full disk
    assert not (tmp_path / "corrupt").exists()
    assert (tmp_path / str(busy) / MANIFEST).read_bytes() == before      # untouched, not isolated
    assert buffer.degraded and buffer.metrics()["recovery_pending"] == 1
    assert buffer.ids() == [quiet] and saves == [str(busy)]              # unchanged manifest: no write
    assert (tmp_path / str(quiet) / MANIFEST).read_bytes() == quiet_before

    monkeypatch.undo()                                                   # space is freed
    assert buffer.reserve("post") is not None and buffer.degraded       # not yet: retry has a delay
    clock.advance(31)
    assert buffer.next_due("post") is not None                           # the retry happens here
    assert not buffer.degraded and set(buffer.ids()) == {busy, quiet}
    state = buffer.state(busy)
    assert state["alert"] == "pending" and state["recording"] == "closed" and state["snapshot"]
    job = buffer.reserve("post", busy)
    assert job is not None and job.payload()["camera_id"] == 1


def test_p0_3_a_proven_corrupt_manifest_is_still_isolated(tmp_path, clock):
    uid = uuid.uuid4()
    EventBuffer(tmp_path, clock=clock).begin(uid, BODY)
    (tmp_path / str(uid) / MANIFEST).write_text("{not json")
    buffer = EventBuffer(tmp_path, clock=clock)
    assert buffer.ids() == [] and not buffer.degraded
    assert len(list((tmp_path / "corrupt").iterdir())) == 1


# --- P0 #4: X-Edge-Key never follows a redirect -----------------------------------------------

class Transport:
    """The network below requests' own redirect handling: the API host answers with a
    redirect to another origin, which would happily read the edge key."""

    def __init__(self, status):
        self.status = status
        self.calls = []

    def send(self, adapter, request, **kw):
        self.calls.append((request.method, request.url, dict(request.headers)))
        response = requests.Response()
        response.request, response.url, response.raw = request, request.url, io.BytesIO(b"")
        if request.url.startswith("http://proxy/"):
            response.status_code = self.status
            response.headers["Location"] = "https://evil.example/steal"
            response._content = b""
        else:
            response.status_code = 200
            response._content = b"{}"
        return response


@pytest.fixture
def transport(monkeypatch):
    def install(status):
        t = Transport(status)
        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", lambda self, request, **kw: t.send(self, request, **kw))
        return t
    return install


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_p0_4_cross_origin_redirect_is_never_followed_nor_leaks_the_key(transport, tmp_path, clock, status):
    t = transport(status)
    # Sanity: plain requests would follow it and hand X-Edge-Key to the other origin.
    requests.request("POST", "http://proxy/api/v1/edge/events/x", headers={"X-Edge-Key": KEY}, timeout=1)
    assert t.calls[-1][1] == "https://evil.example/steal" and t.calls[-1][2].get("X-Edge-Key") == KEY
    t.calls.clear()

    response = api().send("POST", f"/api/v1/edge/events/{uuid.uuid4()}", json={}, timeout=1)
    assert response.status_code == status
    with pytest.raises(RedirectRefused):
        api().get_config()
    with pytest.raises(RedirectRefused):
        api().heartbeat(1, 1, [])

    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    em = emitter(buffer, clock)
    assert em.run_once("alerts")
    state = buffer.state(uid)
    assert state["alert"] == "pending" and "redirect refused" in state["errors"]["post"]  # retried, not rejected
    assert em.stats["redirects"] == 1 and em.stats["rejected"] == 0
    assert all(url.startswith("http://proxy/") for _, url, _ in t.calls)  # never the other origin


def test_p0_4_not_modified_is_still_a_valid_conditional_answer(http):
    http({("GET", "/edge/config"): [FakeResponse(304, ValueError("no body"))]})
    assert api().get_config(3) is None


# --- P1 #5: bounded admission of alerts, counted snapshots, alerts before evidence ------------

def test_p1_5_admission_limits_are_exact_with_persistence_blocked(tmp_path):
    mono, wall = FakeClock(1000.0), FakeClock(1_700_000_000.0)
    fb = FrameBuffer(10, 30, camera_id=1, monotonic=mono, clock=wall)
    n = len(make_jpeg(90))
    buffer = EventBuffer(tmp_path / "buffer", clock=wall)
    manager = EventManager(buffer, Hb(), clock=wall, monotonic=mono, max_pending_sessions=3,
                           max_queued_bytes=10 * n, alert_reserve_bytes=4 * n)

    def capture():
        meta = fb.set_frame(make_image(90))
        frame = fb.get_frame(timeout=0)
        fb.annotate(meta, [])
        mono.advance(0.1)
        wall.advance(0.1)
        return Frame(frame.id, None, [BOX], frame.ts, meta=meta)

    hits = [capture() for _ in range(10)]
    assert all(ref.nbytes == n for ref in fb.buffer)
    a = manager.confirm(1, fb, [hits[-1]])
    assert manager.metrics()["queued_bytes"] == n             # the pinned snapshot is counted
    b = manager.confirm(1, fb, [hits[-1]])
    assert manager.metrics()["queued_bytes"] == n             # the same reference: counted once
    manager.record_once()                                     # persistence never runs meanwhile
    m = manager.metrics()
    assert m["queued_bytes"] == 6 * n                         # evidence stops at budget - reserve
    assert manager.stats["dropped_frames"] == 8               # frames 5..8 of both windows
    c = manager.confirm(1, fb, [capture()])                   # the reserve is for alerts:
    assert not c.rejected and manager.metrics()["queued_bytes"] == 7 * n
    d = manager.confirm(1, fb, [capture()])                   # pending sessions are bounded
    assert d.rejected and manager.stats["refused_alerts"] == 1 and manager.stats["lost_alerts"] == 1
    m = manager.metrics()
    assert (m["pending_sessions"], m["queued_alerts"]) == (3, 3)
    assert m["peak_queued_bytes"] <= 10 * n

    kinds = []
    run = manager._run
    manager._run = lambda kind, session, item: (kinds.append(kind), run(kind, session, item))
    manager.process_queue()
    assert kinds[:3] == ["begin"] * 3 and "begin" not in kinds[3:]  # alerts before any evidence
    assert all(s.accepted.is_set() for s in (a, b, c))
    assert manager.metrics()["queued_bytes"] == 0
    assert manager.stop(timeout=1)
    manager.process_queue()
    assert manager.metrics()["pending_sessions"] == 0 and fb.metrics()["pinned_refs"] == 0
    assert len(buffer) == 3


# --- P1 #6: a full encoder parks the dispatcher (no spin) until it frees capacity -------------

def test_p1_6_full_encoder_parks_the_dispatcher_and_wakes_it_on_capacity(tmp_path, clock, mp4, monkeypatch):
    buffer = EventBuffer(tmp_path, clock=clock)
    uids = [uuid.uuid4(), uuid.uuid4()]
    for uid in uids:
        buffer.begin(uid, BODY)
        buffer.append(uid, 0, make_jpeg(1), {"t": 0.0})
        buffer.close(uid)
        clock.advance(1)
    queue = Encoder(max_jobs=1, max_bytes=10**9)     # not started: its jobs run on this thread
    manager = EventManager(buffer, None, clock=clock, encode_queue=queue, idle_s=60,
                           encoder=lambda frames, out, **kw: out.write_bytes(mp4))
    dispatches, saves = [0], [0]
    dispatch, save = manager.dispatch_encode, EventBuffer._save

    def counting_dispatch():
        dispatches[0] += 1
        return dispatch()

    def counting_save(self, path, state):
        saves[0] += 1
        return save(self, path, state)

    peeks = [0]
    peek = buffer.peek

    def failing_once(*a, **kw):
        peeks[0] += 1
        if peeks[0] == 1:
            raise RuntimeError("transient dispatcher bug")
        return peek(*a, **kw)

    manager.dispatch_encode = counting_dispatch
    monkeypatch.setattr(EventBuffer, "_save", counting_save)
    buffer.peek = failing_once
    loop = threading.Thread(target=manager._encode_loop, daemon=True)
    loop.start()
    try:
        assert wait_until(lambda: queue.metrics()["queued_jobs"] == 1)
        assert manager.stats["dispatch_errors"] == 1          # supervised, not dead
        parked_dispatches, parked_saves = dispatches[0], saves[0]
        threading.Event().wait(0.3)                           # the second recording is due all along
        assert dispatches[0] - parked_dispatches <= 1         # parked, not spinning
        assert saves[0] == parked_saves                       # and no manifest churn
        assert buffer.state(uids[1])["recording"] == "closed"
        started = time.monotonic()
        assert queue.run_one()                                # capacity freed: woken at once (idle_s=60)
        assert wait_until(lambda: buffer.state(uids[1])["recording"] == "encoding", 2.0)
        assert time.monotonic() - started < 2.0
        assert queue.run_one()
    finally:
        manager._halt.set()
        queue.stop(0)
        buffer.notify()
        loop.join(2)
    assert not loop.is_alive()
    assert [buffer.state(u)["recording"] for u in uids] == ["ready", "ready"]


# --- P1 #7: the MP4 always has room; a clip that cannot fit fails in bounded time -------------

def noise_jpeg(low=1.02 * 2**20, high=1.15 * 2**20):
    rng = np.random.default_rng(7)
    probe = len(cv2.imencode(".jpg", rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))[1])
    side = int((((low + high) / 2) / (probe / 512**2)) ** 0.5)
    data = cv2.imencode(".jpg", rng.integers(0, 256, (side, side, 3), dtype=np.uint8))[1].tobytes()
    assert low <= len(data) <= high, len(data) / 2**20
    return data


def test_p1_7_large_valid_jpeg_with_a_2mib_budget_is_encoded_and_published(tmp_path, clock, mp4):
    budget = 2 * 1024**2
    jpeg = noise_jpeg()       # alone, the old claim (>= the JPEGs, at least 1 MiB) never fitted
    buffer = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    assert buffer.append(uid, 0, jpeg, {"t": 0.0})
    buffer.close(uid)
    manager = EventManager(buffer, None, clock=clock,
                           encoder=lambda frames, out, **kw: out.write_bytes(mp4))
    assert manager.encode_once()
    state = buffer.state(uid)
    assert state["recording"] == "ready" and state["clip"]["size"] == len(mp4)
    assert buffer.used_bytes() <= budget


def test_p1_7_a_clip_that_never_fits_fails_after_bounded_retries(tmp_path, clock, mp4):
    buffer = EventBuffer(tmp_path, clock=clock, max_bytes=2 * 1024**2)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    buffer.append(uid, 0, make_jpeg(3), {"t": 0.0})
    buffer.close(uid)

    class Huge:  # what the encoder reports: far more than the whole budget
        def info(self):
            return {"size": 10**9, "sha256": "0" * 64}

    def encode(frames, out, **kw):
        out.write_bytes(mp4)
        return Huge()

    manager = EventManager(buffer, None, clock=clock, encoder=encode, budget_retries=3)
    rounds = 0
    while buffer.next_due("encode") is not None:
        rounds += 1
        assert rounds <= 10, "budget retries are not bounded"
        clock.now = max(clock.now, buffer.next_due("encode"))
        assert manager.encode_once()
    state = buffer.state(uid)
    assert rounds == 4 and state["recording"] == "terminal_failure"
    assert "budget" in state["errors"]["encode"] and buffer.stats["encode_budget_failures"] == 4
    assert state["alert"] == "pending"                       # the alert itself is unaffected


# --- P1 #8: a persistent 404 on one clip never monopolises the upload lane --------------------

def test_p1_8_repeated_404_backs_off_and_lets_the_next_clip_through(http, tmp_path, clock, mp4):
    stuck, other = uuid.uuid4(), uuid.uuid4()
    buffer = EventBuffer(tmp_path, clock=clock)
    for n, uid in enumerate((stuck, other)):
        buffer.begin(uid, BODY, created=clock.now + n)       # the stuck one is the oldest
        buffer.append(uid, 0, make_jpeg(1))
        buffer.close(uid)
        assert buffer.publish(buffer.reserve("encode", uid), mp4)
        assert buffer.complete(buffer.reserve("post", uid), event_ack(uid))
    fake = http({
        ("PUT", f"/events/{stuck}/clip"): [FakeResponse(404, {"detail": "Event not found"})],
        ("POST", f"/events/{stuck}"): [FakeResponse(200, event_ack(stuck, created=False))],
        ("PUT", f"/events/{other}/clip"): [FakeResponse(200, {"id": str(other), "size_bytes": len(mp4)})],
    })
    em = emitter(buffer, clock)
    for _ in range(6):                                       # time does not move
        em.run_once("clips")
    assert buffer.state(other) is None and em.stats["clips"] == 1   # delivered and released
    puts = [url for m, url, _ in fake.calls if m == "PUT"]
    assert puts.count(f"http://proxy/api/v1/edge/events/{stuck}/clip") == 1
    state = buffer.state(stuck)
    assert state["upload"] == "reconciling" and state["due"]["reconcile"] > clock.now
    # Later 404s back off exponentially instead of hammering the API.
    waits = []
    for _ in range(4):
        clock.now = buffer.next_due(("reconcile", "put"))
        while em.run_once("clips"):
            pass
        waits.append(buffer.next_due(("reconcile", "put")) - clock.now)
    assert waits == sorted(waits) and waits[-1] > waits[0]


# --- P1 #9 and P2 #21: overflow-free backoff, lease always released, bounded metric -----------

def test_p1_9_backoff_after_2000_attempts_never_overflows(tmp_path, clock):
    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    job = buffer.reserve("post")
    job.state["attempts"]["post"] = 2000
    em = emitter(buffer, clock, max_backoff_s=300)
    assert em._backoff(job) - clock.now == 300               # saturated, no OverflowError


def test_p1_9_lease_is_released_even_if_the_backoff_itself_fails(tmp_path, clock, monkeypatch):
    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    em = emitter(buffer, clock, max_backoff_s=300)

    def boom(job):
        raise RuntimeError("bug in the request path")

    def overflow(job, response=None, floor=0.0):
        raise OverflowError("int too large to convert to float")

    monkeypatch.setattr(em, "_post", boom)
    monkeypatch.setattr(em, "_backoff", overflow)
    assert em.run_once("alerts")
    state = buffer.state(uid)
    assert state["leases"] == {} and state["alert"] == "pending"
    assert state["due"]["post"] == clock.now + 300 and "internal" in state["errors"]["post"]


def test_p2_21_first_attempt_latencies_are_bounded(tmp_path, clock):
    em = emitter(EventBuffer(tmp_path, clock=clock), clock)
    for k in range(1500):
        em.first_attempt_ms.append(k)
    assert len(em.first_attempt_ms) == 1000 and em.first_attempt_ms[0] == 500


# --- P1 #10: an offline restart applies exactly the configuration that ran --------------------

BOWTIE = {"id": "bad", "name": "Self-intersecting", "polygon": [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]]}


@pytest.fixture
def server(http):
    s = Server(raw_config())
    http(s.replies())
    return s


def test_p1_10_invalid_zones_never_reach_the_stored_copy(server, tmp_path):
    store = ConfigStore(tmp_path / "config.json")
    hb = Heartbeat(api(), {}, store=store)
    hb.beat()                                                 # v2 with valid zones
    bad = raw_config(version=3)
    camera(bad, 1)["zones"] = [BOWTIE]
    server.raw = bad
    hb.beat()
    live = hb.config.camera(1)
    assert hb.applied_config_version == 3 and live.zones[0].id == "fence01" and live.zones_error
    stored = json.loads(store.path.read_text())
    assert camera(stored, 1)["zones"] == camera(raw_config(), 1)["zones"]   # never the invalid list

    server.down = True                                        # restart without network
    restarted = Heartbeat(api(), {}, store=store)
    assert restarted.load_offline() and restarted.applied_config_version == 3
    again = restarted.config.camera(1)
    assert again.zones == live.zones and again.zones_error == live.zones_error
    # Invalid zones and nothing valid before: suspended now, suspended after a restart.
    fresh = ConfigStore(tmp_path / "fresh.json")
    hb2 = Heartbeat(api(), {}, store=fresh)
    server.down = False
    hb2.beat()
    assert hb2.config.camera(1).zones is None
    hb2b = Heartbeat(api(), {}, store=fresh)
    assert hb2b.load_offline() and hb2b.config.camera(1).zones is None


# --- P1 #11: the heartbeat never confirms a configuration whose application failed ------------

def test_p1_11_failed_reconciliation_is_not_reported_and_is_retried(server):
    hb = Heartbeat(api(), {})
    made = []

    def factory(runtime, source):
        made.append(runtime.camera.id)
        if len(made) == 1:
            raise RuntimeError("capture pipeline could not start")
        return FakeWorker(runtime)

    supervisor = CameraSupervisor(factory, hb)
    hb.listeners.append(supervisor.apply)
    hb.beat()
    assert hb.applied_config_version is None and hb.degraded and hb.pending_config.version == 2
    assert supervisor.applied_version is None and hb.stats["apply_failures"] == 1
    hb.beat()                                                 # nothing new announced: retried anyway
    assert made == [7, 7] and supervisor.applied_version == 2
    assert hb.applied_config_version == 2 and not hb.degraded and hb.pending_config is None
    assert [b["config_version"] for b in server.beats] == [None, 2]
    assert server.gets == [None]                              # re-applied, not re-downloaded


def test_p1_11_failed_application_keeps_the_previous_applied_version(server):
    hb = Heartbeat(api(), {})
    hb.beat()
    broken = {"on": True}
    hb.listeners.append(lambda cfg: not broken["on"])
    server.raw = raw_config(version=3)
    hb.beat()
    assert hb.applied_config_version == 2 and hb.degraded and server.beats[-1]["config_version"] == 2
    hb.beat()
    assert server.beats[-1]["config_version"] == 2           # still the old one
    broken["on"] = False
    hb.beat()
    assert hb.applied_config_version == 3 and server.beats[-1]["config_version"] == 3


# --- P1 #12: inference errors are survived, and a failing worker is never "streaming" ---------

class Flaky(ScriptedRecognizer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.broken = True

    def recognize(self, image):
        if self.broken:
            self.calls += 1
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return super().recognize(image)


class StubApi:
    def __init__(self):
        self.beats = []

    def heartbeat(self, version, uptime, cameras):
        self.beats.append(cameras)
        return {"latest_config_version": version}


def test_p1_12_recognizer_errors_back_off_and_mark_the_worker_unhealthy():
    rig = WorkerRig(min_frames=1, recognizer=Flaky({0, 1, 2, 3}))
    worker = rig.worker
    worker.max_errors = 3
    stub = StubApi()
    hb = Heartbeat(stub, {2: rig.fb}, monotonic=rig.mono)
    hb.workers = {2: worker}
    delays = []
    for i in range(3):
        rig.fb.set_frame(make_image(i))
        delays.append(worker.step())
    assert delays == [0.1, 0.2, 0.4]                          # bounded exponential backoff
    assert not worker.healthy and worker.stats["errors"] == 3 and "CUDA" in worker.last_error
    hb.beat()
    assert stub.beats[-1] == [{"camera_id": 2, "streaming": False}] and hb.degraded  # frames are fresh
    rig.recognizer.broken = False
    rig.fb.set_frame(make_image(3))
    assert worker.step() == 0.0 and worker.healthy and rig.em.events == [[3]]
    hb.beat()
    assert stub.beats[-1] == [{"camera_id": 2, "streaming": True}]


def test_p1_12_the_loop_thread_survives_a_failing_recognizer():
    rig = WorkerRig(min_frames=1, recognizer=Flaky({0}))
    worker = rig.worker
    worker.error_backoff_s = worker.error_backoff_max_s = 0.001
    worker.poll_s = 0.01
    worker.thread.start()
    try:
        for i in range(worker.max_errors):
            rig.fb.set_frame(make_image(i))
            assert wait_until(lambda: worker.stats["errors"] > i)
        assert worker.thread.is_alive() and not worker.healthy
        rig.recognizer.broken = False
        rig.fb.set_frame(make_image(9))
        assert wait_until(lambda: worker.healthy)
    finally:
        assert worker.stop(timeout=2)


# --- P1 #13: a result whose stream epoch ended during inference is dropped --------------------

def test_p1_13_result_of_an_epoch_that_ended_during_inference_raises_no_alert():
    class Reconnecting(ScriptedRecognizer):
        reconnect = True

        def recognize(self, image):
            out = super().recognize(image)
            if self.reconnect:
                rig.fb.new_epoch()                            # the RTMP source reconnects meanwhile
            return out

    rig = WorkerRig(min_frames=1, recognizer=Reconnecting({0, 1}))
    rig.step(person=True)                                     # epoch 0 frame, analysed as epoch 1 starts
    assert rig.em.events == [] and rig.worker.stats["stale_results"] == 1
    assert rig.worker.machine.stats["steps"] == 0 and rig.worker.stats["analysed"] == 0  # never applied
    rig.recognizer.reconnect = False
    rig.step(person=True)                                     # a frame of the live epoch alerts as usual
    assert rig.em.events == [[1]]


# --- P1 #14: re-association never merges two people and keeps the key map bounded ------------

def test_p1_14_retired_key_next_to_its_successor_is_another_person():
    cam = Cam(min_frames=2)
    cam.frames(3, P(1, x=0.40))
    cam.frames(2)                                             # occlusion
    cam.frames(3, P(7, x=0.42))                               # new id, re-associated
    assert cam.stats["reassociated"] == 1 and len(cam.alerts) == 1
    cam.frames(3, P(7, x=0.42), P(1, x=0.80))                 # the old id is back, elsewhere, at once
    ids = cam.machine.identities
    assert ids[(1, 1)] is not ids[(1, 7)]
    assert len(cam.alerts) == 2 and cam.alerts[1].episode.identity is ids[(1, 1)]


def test_p1_14_five_hundred_id_switches_keep_one_key_per_identity():
    cam = Cam(min_frames=2)
    for k in range(500):
        cam.frames(2, P(100 + k, x=0.40 + 0.002 * (k % 2)))
    assert len(cam.alerts) == 1 and cam.stats["reassociated"] == 499
    assert len(cam.machine.identities) == 1 and len(cam.machine.track_zone) <= 1
    (ident,) = cam.machine.identities.values()
    assert ident.keys == {(1, 599)}


# --- P1 #15: votes never add up across zones ---------------------------------------------------

def test_p1_15_a_a_b_a_does_not_confirm_with_frames_0_1_3():
    cam = Cam(kind="fixed", zones=[LEFT, RIGHT], min_frames=3, static=False)
    for x in (0.3, 0.3, 0.8, 0.3):
        cam.frame(P(1, x=x))
    assert cam.alerts == [] and cam.stats["zone_changes"] >= 1
    cam.frames(2, P(1, x=0.3))                                # three fresh votes in A
    (alert,) = cam.alerts
    assert alert.episode.zone_id == "left" and [f.id for f in alert.frames] == [3, 4, 5]


def test_p1_15_leaving_every_zone_is_only_a_miss():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=3, static=False)
    for x in (0.3, 0.3, 0.8, 0.3):                            # 0.8 is outside every zone
        cam.frame(P(1, x=x))
    (alert,) = cam.alerts
    assert [f.id for f in alert.frames] == [0, 1, 3] and cam.stats["zone_changes"] == 0


# --- P1 #16: a statically suppressed episode alerts once its subject moves --------------------

def test_p1_16_suppressed_motionless_person_alerts_when_it_starts_moving():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=3, cooldown_s=20, static=True, static_s=60)
    spot = dict(x=0.3, y=0.7)
    cam.frames(71, P(1, **spot), dt=1.0)                      # alert, then motionless for 70 s
    cam.frames(25, dt=1.0)                                    # exit and cooldown
    cam.frames(5, P(2, **spot), dt=1.0)                       # same place, still: a repetition
    assert len(cam.alerts) == 1 and cam.stats["suppressed_static"] == 1
    extends = len(cam.extends)
    for k in range(1, 5):                                     # ...and now it walks away
        cam.frame(P(2, x=0.3 - 0.05 * k, y=0.7), dt=1.0)
    assert len(cam.alerts) == 2 and cam.stats["promoted_static"] == 1
    promoted = cam.alerts[1]
    assert promoted.episode.notified and promoted.episode.reason is None
    assert promoted.frames[0].objs and len(cam.extends) == extends + 3  # one alert, then its episode


# === Re-verification of the audit (attempt 2): the 7 remaining defects ========================

import av  # noqa: E402

import eventbuffer  # noqa: E402
from episodes import Params  # noqa: E402
from test_worker import RecordingEventManager  # noqa: E402
from worker import Worker  # noqa: E402
from zones import ZoneMap, validate_zones  # noqa: E402

PYAV_IO_ERRORS = [
    pytest.param(lambda: av.error.OSError(errno.EIO, "Input/output error"), id="EIO"),
    pytest.param(lambda: av.error.OSError(errno.ENOSPC, "No space left on device"), id="ENOSPC"),
    pytest.param(lambda: av.error.MemoryError(errno.ENOMEM, "Cannot allocate memory"), id="ENOMEM"),
    pytest.param(lambda: av.error.PermissionError(errno.EACCES, "Permission denied"), id="EACCES"),
]


def pyav_failing(monkeypatch, make_error):
    """PyAV reports a system error while opening an MP4 that is perfectly valid."""
    calls = []

    def failing(*a, **kw):
        calls.append(a)
        raise make_error()

    monkeypatch.setattr(av, "open", failing)
    return calls


# --- P0 #3 (remaining): PyAV I/O errors are I/O, never corruption; fsync after promotion ------

@pytest.mark.parametrize("make_error", PYAV_IO_ERRORS)
def test_p0_3_pyav_io_error_keeps_a_valid_legacy_clip_and_retries(tmp_path, clock, mp4, monkeypatch, make_error):
    uid = uuid.uuid4()
    old = legacy(tmp_path, uid, BODY, mp4)
    calls = pyav_failing(monkeypatch, make_error)
    buffer = EventBuffer(tmp_path, clock=clock)
    assert calls                                                        # the error really happened
    assert buffer.degraded and buffer.metrics()["recovery_pending"] == 1
    assert old.exists() and (old / "clip.mp4").read_bytes() == mp4      # untouched, not isolated
    assert not (tmp_path / "corrupt").exists() and not (tmp_path / "failed").exists()
    assert buffer.ids() == []

    monkeypatch.undo()                                                  # the I/O problem is gone
    clock.advance(31)
    assert buffer.next_due("post") is not None                          # the retry migrates it
    assert not buffer.degraded and buffer.ids() == [uid] and not old.exists()
    state = buffer.state(uid)
    assert state["recording"] == "ready" and state["clip"]["sha256"] == hashlib.sha256(mp4).hexdigest()
    assert not (tmp_path / "corrupt").exists() and not (tmp_path / "failed").exists()


@pytest.mark.parametrize("make_error", PYAV_IO_ERRORS)
def test_p0_3_pyav_io_error_keeps_a_confirmed_canonical_entry_and_retries(tmp_path, clock, mp4, monkeypatch,
                                                                         make_error):
    uid = uuid.uuid4()
    buffer = EventBuffer(tmp_path, clock=clock)
    buffer.begin(uid, BODY)
    buffer.close(uid)                                     # its only evidence is the validated MP4
    assert buffer.publish(buffer.reserve("encode", uid), mp4)
    assert buffer.complete(buffer.reserve("post", uid), event_ack(uid))
    entry = tmp_path / str(uid)
    manifest = (entry / MANIFEST).read_bytes()
    assert buffer.state(uid)["upload"] == "pending"

    calls = pyav_failing(monkeypatch, make_error)
    buffer = EventBuffer(tmp_path, clock=clock)           # restart while the disk misbehaves
    assert calls
    assert buffer.degraded and buffer.ids() == []
    assert (entry / MANIFEST).read_bytes() == manifest and (entry / "clip.mp4").read_bytes() == mp4
    assert not list(entry.glob("invalid-*"))              # the clip was not set aside as invalid
    assert not (tmp_path / "corrupt").exists() and not (tmp_path / "failed").exists()

    monkeypatch.undo()
    clock.advance(31)
    assert buffer.next_due(("reconcile", "put")) is not None
    assert not buffer.degraded and buffer.ids() == [uid]
    state = buffer.state(uid)
    assert state["recording"] == "ready" and state["upload"] == "pending" and state["alert"] == "confirmed"
    assert state["clip"]["sha256"] == hashlib.sha256(mp4).hexdigest()


def test_p0_3_a_truly_unreadable_mp4_is_still_corruption(tmp_path, clock, mp4):
    uid = uuid.uuid4()
    broken = mp4[:8] + b"\0" * (len(mp4) - 8)             # MP4 signature, garbage inside
    old = legacy(tmp_path, uid, BODY, broken)
    buffer = EventBuffer(tmp_path, clock=clock)
    assert not buffer.degraded and not old.exists()
    assert len(list((tmp_path / "corrupt").iterdir())) == 1


def test_p0_3_failed_fsync_after_promoting_a_staging_directory_keeps_it_indexed(tmp_path, clock, monkeypatch):
    uid = uuid.uuid4()
    buffer = EventBuffer(tmp_path, clock=clock)
    buffer.begin(uid, BODY, make_jpeg(1))
    buffer.append(uid, 0, make_jpeg(2), {"t": 0.0})
    buffer.close(uid)
    (tmp_path / str(uid)).rename(tmp_path / f".new-{uid}")   # crash between staging and its rename
    real = eventbuffer.sync_dir
    failing = {"on": True}
    root_syncs = []

    def sync_dir(path):
        if Path(path) == tmp_path:
            root_syncs.append(failing["on"])
            if failing["on"]:
                raise OSError(errno.EIO, "Input/output error")
        return real(path)

    monkeypatch.setattr(eventbuffer, "sync_dir", sync_dir)
    buffer = EventBuffer(tmp_path, clock=clock)
    assert root_syncs == [True]                                # the rename happened, its fsync failed
    assert not (tmp_path / f".new-{uid}").exists() and (tmp_path / str(uid) / MANIFEST).exists()
    assert buffer.ids() == [uid]                               # indexed under its canonical name...
    assert buffer.degraded and buffer.metrics()["recovery_pending"] == 1   # ...but not declared durable
    assert buffer.reserve("post", uid) is not None             # and served meanwhile

    clock.advance(31)
    buffer.next_due("post")                                    # the retry runs here: fsync still fails
    assert root_syncs == [True, True] and buffer.degraded and buffer.ids() == [uid]
    failing["on"] = False
    clock.advance(31)
    buffer.next_due("post")                                    # retried again: now durable
    assert root_syncs == [True, True, False] and not buffer.degraded
    assert buffer.ids() == [uid] and "post" in buffer.state(uid)["leases"]   # same entry, never reloaded


# --- P1 #7 (remaining): alerts taking the MP4 margin never push a publication over max_bytes ---

def tiny_noise_jpeg(seed):
    rng = np.random.default_rng(seed)
    return cv2.imencode(".jpg", rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))[1].tobytes()


def test_p1_7_alerts_consuming_the_margin_never_let_a_clip_exceed_max_bytes(tmp_path, clock, mp4, monkeypatch):
    budget, slot = 65536, eventbuffer.SLOT
    seen = []
    commit = EventBuffer._commit

    def checked_commit(self, path, state):                      # measured inside the lock, every change
        commit(self, path, state)
        seen.append(self._used())

    monkeypatch.setattr(EventBuffer, "_commit", checked_commit)
    buffer = EventBuffer(tmp_path, clock=clock, max_bytes=budget)

    def check():
        seen.append(buffer.used_bytes())
        assert max(seen) <= budget, max(seen)

    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    n = 0
    # Valid JPEGs until the recording, two more alerts and the MP4 no longer fit together.
    while buffer.state(uid)["bytes"] + 3 * 2 * slot + len(mp4) <= budget:
        assert buffer.append(uid, n, tiny_noise_jpeg(n), {"t": n / 10})
        n += 1
        check()
    buffer.close(uid)
    extra = [uuid.uuid4(), uuid.uuid4()]
    for other in extra:                                         # alerts have priority over the margin
        assert buffer.begin(other, BODY)
        check()
    assert buffer._used(margins=False) + len(mp4) > budget      # the exact audit scenario
    manager = EventManager(buffer, None, clock=clock, encoder=lambda frames, out, **kw: out.write_bytes(mp4),
                           budget_retries=3)
    assert manager.encode_once()
    check()
    state = buffer.state(uid)
    assert state["recording"] == "closed" and not state.get("clip") and "budget" in state["errors"]["encode"]
    assert not (tmp_path / str(uid) / "clip.mp4").exists() and buffer.stats["encode_budget_failures"] == 1

    # Bounded retries: the clip is never published over budget, it finally fails terminally.
    rounds = 0
    while buffer.next_due("encode") is not None:
        rounds += 1
        assert rounds <= 10
        clock.now = max(clock.now, buffer.next_due("encode"))
        assert manager.encode_once()
        check()
    state = buffer.state(uid)
    assert rounds == 3 and state["recording"] == "terminal_failure" and state["alert"] == "pending"
    assert max(seen) <= budget


def test_p1_7_the_clip_is_published_once_the_alerts_free_their_room(tmp_path, clock, mp4):
    budget, slot = 65536, eventbuffer.SLOT
    buffer = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    uid = uuid.uuid4()
    buffer.begin(uid, BODY)
    n = 0
    while buffer.state(uid)["bytes"] + 3 * 2 * slot + len(mp4) <= budget:
        buffer.append(uid, n, tiny_noise_jpeg(n), {"t": n / 10})
        n += 1
    buffer.close(uid)
    extra = [uuid.uuid4(), uuid.uuid4()]
    for other in extra:
        buffer.begin(other, BODY)
    manager = EventManager(buffer, None, clock=clock, encoder=lambda frames, out, **kw: out.write_bytes(mp4))
    assert manager.encode_once() and buffer.state(uid)["recording"] == "closed"   # refused, not over budget
    for other in extra:                                         # delivered: they leave the buffer
        buffer.close(other, "no evidence")
        assert buffer.complete(buffer.reserve("post", other), event_ack(other))
    assert buffer.state(extra[0]) is None and buffer.state(extra[1]) is None
    clock.now = buffer.next_due("encode")
    assert manager.encode_once()
    state = buffer.state(uid)
    assert state["recording"] == "ready" and state["clip"]["size"] == len(mp4)
    assert buffer.used_bytes() <= budget


# --- P1 #11 (remaining): no confirmation before the reconfiguration really took effect --------

def real_worker_factory(made, recognizer=None, poll_s=0.01):
    def factory(runtime, source):
        fb = FrameBuffer(10, 30, camera_id=runtime.camera.id)
        worker = Worker(RecordingEventManager(), runtime.camera.id, recognizer=recognizer or ScriptedRecognizer(),
                        framebuffer=fb, runtime=runtime, poll_s=poll_s)
        made.append(worker)
        return worker
    return factory


def test_p1_11_reconfigure_raising_keeps_v2_degraded_and_is_retried(server):
    made = []
    hb = Heartbeat(api(), {})
    supervisor = CameraSupervisor(real_worker_factory(made), hb, apply_timeout=2.0)
    hb.listeners.append(supervisor.apply)
    try:
        hb.beat()
        (worker,) = made
        assert hb.applied_config_version == 2 and not hb.degraded and worker.thread.is_alive()
        real = worker.machine.reconfigure
        attempts = []

        def broken(*a, **kw):
            attempts.append(a[2])
            raise RuntimeError("zone index could not be rebuilt")

        worker.machine.reconfigure = broken                      # runs on the worker's own thread
        server.raw = raw_config(version=3, detection={"confidence_threshold": 0.6, "cooldown_seconds": 20,
                                                      "min_frames": 2})
        hb.beat()
        assert attempts == [3] and worker.stats["config_failures"] == 1 and "zone index" in worker.config_error
        assert hb.applied_config_version == 2 and hb.degraded and hb.pending_config.version == 3
        assert supervisor.applied_version == 2 and worker.runtime.version == 2 and worker.machine.version == 2
        assert worker.healthy and supervisor.workers == {7: worker}   # still running v2, not replaced
        hb.beat()                                                     # retried, still failing
        assert attempts == [3, 3] and server.beats[-1]["config_version"] == 2 and hb.degraded
        worker.machine.reconfigure = real
        hb.beat()                                                     # retried once more: it works now
        assert hb.applied_config_version == 3 and not hb.degraded and server.beats[-1]["config_version"] == 3
        assert worker.runtime.version == 3 and worker.machine.params.min_frames == 2 and made == [worker]
        assert [b["config_version"] for b in server.beats] == [None, 2, 2, 3]
    finally:
        assert supervisor.stop_all(2)


def test_p1_11_reconfigure_failure_rolls_the_episode_machine_back():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=2, static=False)
    cam.frames(3, P(1, x=0.3))
    (alert,) = cam.alerts
    machine = cam.machine
    before = (machine.version, machine.params, dict(machine.episodes), dict(machine.cooldowns), machine.static)
    moved = {"id": "left", "name": "L", "polygon": [[0, 0], [0.4, 0], [0.4, 1], [0, 1]]}
    new_map = ZoneMap("fixed", validate_zones([moved]))

    class Boom(dict):
        def items(self):                                  # fails half way through, after the exits
            raise RuntimeError("boom")

    machine.zone_alerts = Boom(machine.zone_alerts)
    with pytest.raises(RuntimeError):
        machine.reconfigure(new_map, Params(min_frames=2, static=False), 2, cam.t)
    after = (machine.version, machine.params, dict(machine.episodes), dict(machine.cooldowns), machine.static)
    assert after == before and alert.episode.exited_at is None and machine.zonemap is not new_map


def test_p1_11_disabled_camera_whose_worker_does_not_stop_is_not_confirmed_nor_alerts(server):
    entered, release = threading.Event(), threading.Event()

    class Blocking(ScriptedRecognizer):
        def recognize(self, image):
            entered.set()
            release.wait(5)
            return super().recognize(image)

    server.raw = raw_config(detection={"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1})
    made = []
    hb = Heartbeat(api(), {})
    supervisor = CameraSupervisor(real_worker_factory(made, Blocking({0})), hb, stop_timeout=0.05)
    hb.listeners.append(supervisor.apply)
    try:
        hb.beat()
        (worker,) = made
        assert hb.applied_config_version == 2
        worker.framebuffer.set_frame(make_image(0))              # a person: min_frames=1 would alert
        assert entered.wait(2)                                   # ...but inference is stuck on it

        disabled = raw_config(version=3, detection={"confidence_threshold": 0.5, "cooldown_seconds": 20,
                                                    "min_frames": 1})
        camera(disabled, 7)["enabled"] = False
        server.raw = disabled
        hb.beat()
        assert worker.fenced and worker.thread.is_alive()        # stop() returned False: still draining
        assert hb.applied_config_version == 2 and hb.degraded and hb.pending_config.version == 3
        assert supervisor.applied_version == 2 and supervisor.draining == {7: worker}
        assert server.beats[-1]["config_version"] == 2

        release.set()                                            # the stuck frame completes after stop()
        worker.thread.join(2)
        assert not worker.thread.is_alive()
        assert worker.eventmanager.events == [] and worker.stats["alerts"] == 0 and worker.stats["fenced"] == 1

        hb.beat()                                                # retried: the old worker is gone now
        assert hb.applied_config_version == 3 and not hb.degraded and supervisor.draining == {}
        assert server.beats[-1]["config_version"] == 3 and worker.eventmanager.events == []
    finally:
        release.set()
        assert supervisor.stop_all(2)


# --- P1 #13 (remaining): a reconnection during tracker.update() never confirms the old epoch ---

def test_p1_13_reconnection_during_tracker_update_raises_no_alert():
    rig = WorkerRig(min_frames=1, recognizer=ScriptedRecognizer({0, 1}))
    tracker = rig.worker.tracker
    real = tracker.update
    reconnect = {"on": True}

    def update(*a, **kw):
        result = real(*a, **kw)
        if reconnect["on"]:
            rig.fb.new_epoch()                                   # the RTMP source reconnects meanwhile
        return result

    tracker.update = update
    rig.step(person=True)                                        # epoch 0 frame, epoch 1 starts while tracking
    assert rig.em.events == [] and rig.worker.stats["stale_results"] == 1
    assert rig.worker.stats["analysed"] == 0 and rig.worker.machine.stats["steps"] == 0
    assert rig.worker.machine.episodes == {} and rig.worker.machine.candidates == {}
    reconnect["on"] = False
    rig.step(person=True)                                        # the live epoch alerts as usual
    assert rig.em.events == [[1]] and rig.worker.tracker.epoch == 1


# --- P1 #8 regression: fair dispatch, a due retry is never starved by new work -----------------

def test_p1_8_due_post_retry_is_not_starved_by_fifty_new_posts(tmp_path, clock):
    buffer = EventBuffer(tmp_path, clock=clock)
    retried = uuid.uuid4()
    buffer.begin(retried, BODY)
    assert buffer.complete(buffer.reserve("post", retried), error="HTTP 503", retry_at=clock.now + 5)
    clock.advance(1)
    early = uuid.uuid4()
    buffer.begin(early, BODY)                                   # ready while the retry backs off
    job = buffer.reserve("post")
    assert job.uid == early                                     # backing off: not eligible, lets it through
    clock.advance(4)                                            # the retry is due now
    fresh = []
    for _ in range(50):
        clock.advance(0.01)
        fresh.append(uuid.uuid4())
        buffer.begin(fresh[-1], BODY)
    order = []
    while (job := buffer.reserve("post")) is not None:
        order.append(job.uid)
    assert order[0] == retried and order[1:] == fresh            # then the new ones, oldest first


def test_p1_8_due_clip_retry_is_not_starved_by_thirty_new_puts(tmp_path, clock, mp4):
    buffer = EventBuffer(tmp_path, clock=clock)

    def ready_clip(uid):
        buffer.begin(uid, BODY)
        buffer.append(uid, 0, make_jpeg(1))
        buffer.close(uid)
        assert buffer.publish(buffer.reserve("encode", uid), mp4)
        assert buffer.complete(buffer.reserve("post", uid), event_ack(uid))

    retried, other = uuid.uuid4(), uuid.uuid4()
    ready_clip(retried)
    put = buffer.reserve(("reconcile", "put"), retried)
    assert buffer.complete(put, error="HTTP 503", retry_at=clock.now + 5)   # ambiguous PUT: reconcile later
    clock.advance(1)
    ready_clip(other)
    assert buffer.reserve(("reconcile", "put")).uid == other    # the retry backs off: the next clip passes
    clock.advance(4)
    fresh = []
    for _ in range(30):
        clock.advance(0.01)
        fresh.append(uuid.uuid4())
        ready_clip(fresh[-1])
    first = buffer.reserve(("reconcile", "put"))
    assert (first.uid, first.op) == (retried, "reconcile")
    rest = []
    while (job := buffer.reserve(("reconcile", "put"))) is not None:
        rest.append(job.uid)
    assert rest == fresh


# --- P1 #16 regression: a promoted alert carries the configuration in force at promotion ------

def test_p1_16_promoted_alert_carries_the_version_applied_when_it_is_promoted():
    cam = Cam(kind="fixed", zones=[LEFT], version=1, min_frames=3, cooldown_s=20, static=True, static_s=60)
    spot = dict(x=0.3, y=0.7)
    cam.frames(71, P(1, **spot), dt=1.0)                      # v1: alert, then motionless for 70 s
    cam.frames(25, dt=1.0)                                    # exit and cooldown
    cam.frames(5, P(2, **spot), dt=1.0)                       # same place, still: suppressed under v1
    assert cam.stats["suppressed_static"] == 1 and cam.alerts[0].episode.version == 1
    (suppressed,) = cam.machine.episodes.values()
    assert suppressed.version == 1 and not suppressed.notified
    same_zones = ZoneMap("fixed", validate_zones([LEFT]))
    assert cam.machine.reconfigure(same_zones, Params(min_frames=3, cooldown_s=20, static=True, static_s=60),
                                   2, cam.t) == []            # v2 applied, the episode survives
    for k in range(1, 5):                                     # and now the person walks away
        cam.frame(P(2, x=0.3 - 0.05 * k, y=0.7), dt=1.0)
    assert len(cam.alerts) == 2 and cam.stats["promoted_static"] == 1
    assert cam.alerts[1].episode is suppressed and cam.alerts[1].episode.version == 2


def test_p1_16_worker_stamps_the_promoted_alert_with_the_applied_version():
    rig = WorkerRig(min_frames=1)
    ep_cam = Cam(kind="fixed", zones=[LEFT], version=1, min_frames=3, cooldown_s=20, static=True, static_s=60)
    rig.worker.machine = ep_cam.machine                       # the worker hands its decisions over
    spot = dict(x=0.3, y=0.7)
    ep_cam.frames(71, P(1, **spot), dt=1.0)
    ep_cam.frames(25, dt=1.0)
    ep_cam.frames(5, P(2, **spot), dt=1.0)
    ep_cam.machine.reconfigure(ZoneMap("fixed", validate_zones([LEFT])),
                               Params(min_frames=3, cooldown_s=20, static=True, static_s=60), 2, ep_cam.t)
    decisions = []
    for k in range(1, 5):
        decisions += ep_cam.frame(P(2, x=0.3 - 0.05 * k, y=0.7), dt=1.0)[0]
    rig.worker._execute([d for d in decisions if d.kind == "confirm"])
    assert [m["config_version"] for m in rig.em.meta] == [2]


# --- Final 3 audit edge-case regressions (P0 #3 begin/legacy sync, P1 #7 deferred bytes, P1 #11 _cv race) ---

def test_p0_3_sync_eio_after_begin_rename_indexes_entry_and_recovers(tmp_path, clock, monkeypatch):
    real_sync = eventbuffer.sync_dir
    fail_sync = {"on": True}

    def flaky_sync(directory):
        if Path(directory) == tmp_path and fail_sync["on"]:
            raise OSError(errno.EIO, "directory fsync failed")
        return real_sync(directory)

    monkeypatch.setattr(eventbuffer, "sync_dir", flaky_sync)
    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    assert buffer.begin(uid, BODY) is True
    assert buffer.state(uid) is not None
    assert buffer.degraded is True
    assert buffer.stats["recovery_io_errors"] >= 1
    assert buffer.reserve("post", uid) is not None

    fail_sync["on"] = False
    assert buffer.retry_recovery() is True
    assert buffer.degraded is False
    assert buffer.state(uid) is not None


def test_p0_3_sync_eio_during_legacy_migration_indexes_and_recovers(tmp_path, clock, monkeypatch):
    uid = uuid.uuid4()
    legacy_dir = tmp_path / f"{1_700_000_000_000_000_000}_{uid}"
    legacy_dir.mkdir()
    (legacy_dir / "event.json").write_text(json.dumps(BODY))

    real_sync = eventbuffer.sync_dir
    fail_sync = {"on": True}

    def flaky_sync(directory):
        if Path(directory) == tmp_path and fail_sync["on"]:
            raise OSError(errno.EIO, "directory fsync failed")
        return real_sync(directory)

    monkeypatch.setattr(eventbuffer, "sync_dir", flaky_sync)
    buffer = EventBuffer(tmp_path, clock=clock)
    assert buffer.state(uid) is not None
    assert buffer.degraded is True

    fail_sync["on"] = False
    assert buffer.retry_recovery() is True
    assert buffer.degraded is False
    assert buffer.state(uid) is not None
    job = buffer.reserve("post", uid)
    assert job is not None and job.uid == uid


@pytest.mark.parametrize("fail_stat", [False, True])
def test_p1_7_deferred_recovery_reserves_bytes_and_never_exceeds_max_bytes(tmp_path, clock, mp4, monkeypatch, fail_stat):
    import av
    budget = 65_536
    first = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    uid = uuid.uuid4()
    first.begin(uid, BODY)
    for idx in range(20):
        first.append(uid, idx, tiny_noise_jpeg(idx), {"t": idx / 10})
    first.close(uid)
    assert first.publish(first.reserve("encode", uid), mp4)
    assert first.complete(first.reserve("post", uid), event_ack(uid))
    assert first.used_bytes() <= budget

    real_info = eventbuffer.clip_file_info
    fail_av = {"on": True}
    real_measure = EventBuffer._entry_disk_bytes

    def flaky_info(path):
        if fail_av["on"]:
            raise av.error.OSError(errno.EIO, "transient pyav io error")
        return real_info(path)

    def flaky_measure(self, path, kind="entry"):
        if fail_stat and fail_av["on"]:
            return 2 * eventbuffer.SLOT, False
        return real_measure(self, path, kind)

    monkeypatch.setattr(eventbuffer, "clip_file_info", flaky_info)
    monkeypatch.setattr(EventBuffer, "_entry_disk_bytes", flaky_measure)
    reopened = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    assert reopened.degraded is True
    assert reopened.used_bytes() <= budget

    admitted = 0
    for _ in range(2):
        try:
            reopened.begin(uuid.uuid4(), BODY)
            admitted += 1
        except BufferError:
            pass
    assert admitted == (0 if fail_stat else 1)

    fail_av["on"] = False
    assert reopened.retry_recovery() is True
    assert reopened.degraded is False
    assert reopened.state(uid) is not None
    assert reopened.used_bytes() <= budget


def test_p1_11_confirm_blocked_on_cv_never_admits_after_stop_returns_false(tmp_path, server):
    buf = EventBuffer(tmp_path)
    em = EventManager(buf, None)
    inside_account = threading.Event()
    release_account = threading.Event()
    real_account = em._account

    def paused_account(*args, **kwargs):
        inside_account.set()
        release_account.wait(5)
        return real_account(*args, **kwargs)

    # Also test blocking right before _cv via _open_window barrier
    before_cv = threading.Event()
    release_before_cv = threading.Event()
    real_open = em._open_window

    def paused_open(*args, **kwargs):
        res = real_open(*args, **kwargs)
        before_cv.set()
        release_before_cv.wait(5)
        return res

    em._open_window = paused_open
    em._account = paused_account
    server.raw = raw_config(detection={"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 1})
    made = []

    def factory(runtime, source):
        fb = FrameBuffer(10, 30, camera_id=runtime.camera.id)
        w = Worker(em, runtime.camera.id, recognizer=ScriptedRecognizer({0}), framebuffer=fb,
                   runtime=runtime, poll_s=0.01)
        made.append(w)
        return w

    hb = Heartbeat(api(), {})
    supervisor = CameraSupervisor(factory, hb, stop_timeout=0.05)
    hb.listeners.append(supervisor.apply)
    try:
        hb.beat()
        (worker,) = made
        worker.framebuffer.set_frame(make_image(0))
        assert before_cv.wait(2)  # deterministic barrier: worker is inside confirm(), before _cv
        release_before_cv.set()
        # Let worker enter _cv and pause deterministically inside _account (if snap_ref exists) or hold _cv
        disabled = raw_config(version=3, detection={"confidence_threshold": 0.5, "cooldown_seconds": 20,
                                                    "min_frames": 1})
        camera(disabled, 7)["enabled"] = False
        server.raw = disabled
        assert inside_account.wait(2)
        hb.beat()
        assert worker.fenced and worker.thread.is_alive()
        assert hb.applied_config_version == 2 and hb.degraded

        release_account.set()
        worker.thread.join(2)
        assert not worker.thread.is_alive()
        em.stop(timeout=2)
        assert buf.reserve("post") is None
        assert worker.stats["alerts"] == 0 and worker.stats["fenced"] >= 1
    finally:
        release_before_cv.set()
        release_account.set()
        supervisor.stop_all(2)
        em.stop(timeout=2)


def test_p1_7_unmeasured_deferred_does_not_evict_existing_pending_clips(tmp_path, clock, mp4, monkeypatch):
    import av
    budget = 256 * 1024
    first = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    uid_fail = uuid.uuid4()
    uid_keep = uuid.uuid4()
    for uid in (uid_fail, uid_keep):
        first.begin(uid, BODY)
        first.append(uid, 0, tiny_noise_jpeg(1), {"t": 0.0})
        first.close(uid)
        assert first.publish(first.reserve("encode", uid), mp4)
        assert first.complete(first.reserve("post", uid), event_ack(uid))

    real_info = eventbuffer.clip_file_info
    real_measure = EventBuffer._entry_disk_bytes

    def flaky_info(path):
        if Path(path).parent.name == str(uid_fail):
            raise av.error.OSError(errno.EIO, "transient pyav io error")
        return real_info(path)

    def flaky_measure(self, path, kind="entry"):
        if Path(path).name == str(uid_fail):
            return 2 * eventbuffer.SLOT, False
        return real_measure(self, path, kind)

    monkeypatch.setattr(eventbuffer, "clip_file_info", flaky_info)
    monkeypatch.setattr(EventBuffer, "_entry_disk_bytes", flaky_measure)
    reopened = EventBuffer(tmp_path, clock=clock, max_bytes=budget)
    assert reopened.degraded is True
    assert reopened.state(uid_keep)["upload"] == "pending"
    with pytest.raises(BufferError):
        reopened.begin(uuid.uuid4(), BODY)
    assert reopened.stats["evicted"] == 0
    assert reopened.state(uid_keep)["upload"] == "pending"


def test_p1_11_confirm_does_not_double_unpin_when_persistence_rejects_after_cv(tmp_path, monkeypatch):
    buf = EventBuffer(tmp_path)
    em = EventManager(buf, None)
    fb = FrameBuffer(10, 30, camera_id=1)
    fb.set_frame(make_image(0))
    frame = fb.get_frame(timeout=0.1)
    frame_no_img = Frame(frame.id, frame.ts, None, [BOX], meta=frame.meta)
    real_notify = em._cv.notify_all

    def reject_immediately():
        # Simulate persistence thread consuming and rejecting session before confirm() returns
        for _, sess, _ in list(em._alerts):
            sess.rejected = True
        real_notify()

    monkeypatch.setattr(em._cv, "notify_all", reject_immediately)
    try:
        sess = em.confirm(1, fb, [frame_no_img], zone_id=None, config_version=1)
        assert sess.rejected is True  # returned cleanly without double-unpinning ValueError
    finally:
        em.stop(timeout=2)
