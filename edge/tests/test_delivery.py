"""Unit tests for EdgeApi and two-phase EventEmitter delivery & failure handling."""
import logging
import uuid

import pytest
import requests

from conftest import KEY, FakeApi, FakeResponse, event_ack, make_jpeg, settle
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter, RedirectRefused, retry_after

BODY = {
    "camera_id": 1, "detected_at": "2026-12-17T15:00:00+00:00", "confidence": 0.85,
    "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}, "zone_id": "z1",
    "config_version": 1, "snapshot_base64": None,
}
UID = uuid.UUID("12345678-1234-5678-1234-567812345678")
POST = ("POST", f"/events/{UID}")
PUT = ("PUT", f"/events/{UID}/clip")


def _emitter(buf, clock, **kw):
    kw.setdefault("rand", lambda: 1.0)
    return EventEmitter(EdgeApi("http://proxy", KEY), buf, clock=clock, **kw)


def _seed(tmp_path, buf, mp4, uid=UID, acked=False, snap=True):
    buf.create_alert(uid, BODY, make_jpeg(3, 240, 320) if snap else None)
    if mp4 is not None:
        p = tmp_path / f"{uid}.mp4"
        p.write_bytes(mp4)
        buf.attach_clip(uid, p)
    if acked:
        buf.next_alert()
        buf.mark_alert_sent(uid, f"/api/v1/edge/events/{uid}/clip", has_clip=False)


def test_edge_api_refuses_redirects_and_external_paths(http):
    fake = http({("GET", "/edge/config"): [FakeResponse(302, headers={"Location": "http://evil.local"})]})
    api = EdgeApi("http://proxy", KEY)
    with pytest.raises(RedirectRefused):
        api.get_config()
    assert fake.calls[0][2]["allow_redirects"] is False
    with pytest.raises(ValueError):
        api.send("PUT", "https://evil.local/clip", timeout=1)
    with pytest.raises(ValueError):
        api.send("PUT", "//evil.local/clip", timeout=1)


@pytest.mark.parametrize("reply", [requests.Timeout("slow"), requests.ConnectionError("down"),
                                   FakeResponse(500), FakeResponse(408), FakeResponse(429)])
def test_transient_post_errors_reschedule_with_backoff(http, tmp_path, clock, reply):
    http({POST: [reply]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None)
    em = _emitter(buf, clock)
    assert em.run_once("alerts")
    e = buf.get(UID)
    assert e["alert_sent"] is False and e["attempts"] == 1 and e["next_retry_at"] == clock() + 1.0
    assert not em.run_once("alerts")


def test_exponential_backoff_bounded_and_retry_after(http, tmp_path, clock):
    http({POST: [FakeResponse(429, headers={"Retry-After": "120"}), FakeResponse(503), FakeResponse(503)]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None)
    em = _emitter(buf, clock, max_backoff_s=8.0)

    assert em.run_once("alerts")
    assert buf.get(UID)["next_retry_at"] == pytest.approx(clock() + 120.0)
    assert retry_after(FakeResponse(503, headers={"Retry-After": "invalid"}), 0) is None

    clock.advance(120.0)
    assert em.run_once("alerts")
    assert buf.get(UID)["next_retry_at"] == pytest.approx(clock() + 2.0)  # attempts=1 -> 2**1
    clock.advance(2.0)
    assert em.run_once("alerts")
    assert buf.get(UID)["next_retry_at"] == pytest.approx(clock() + 4.0)  # attempts=2 -> 2**2


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_sets_flag_and_retries_slowly_without_logging_key(http, tmp_path, clock, status, caplog):
    caplog.set_level(logging.DEBUG)
    http({POST: [FakeResponse(status), FakeResponse(201, event_ack(UID))]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None)
    em = _emitter(buf, clock)

    assert em.run_once("alerts")
    assert em.auth_failed.is_set() and buf.get(UID)["next_retry_at"] >= clock() + 60.0
    assert "EDGE_API_KEY" in caplog.text and KEY not in caplog.text

    clock.now = buf.get(UID)["next_retry_at"]
    assert em.run_once("alerts")
    assert not em.auth_failed.is_set() and buf.get(UID)["alert_sent"] is True


def test_413_shrinks_then_drops_snapshot_then_moves_to_failed(http, tmp_path, clock):
    fake = http({POST: [FakeResponse(413)]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None)
    em = _emitter(buf, clock)
    sizes = []
    for _ in range(3):
        assert em.run_once("alerts")
        snap = fake.calls[-1][2]["json"]["snapshot_base64"]
        sizes.append(len(snap) if snap else 0)
    assert sizes[0] > sizes[1] > 0 and sizes[2] == 0
    assert buf.get(UID) is None and (tmp_path / "failed" / str(UID)).is_dir()


@pytest.mark.parametrize("status", [400, 404, 415, 422])
def test_terminal_4xx_moves_entry_to_failed_without_blocking_others(http, tmp_path, clock, status):
    other = uuid.uuid4()
    server = FakeApi()
    http({POST: [FakeResponse(status)], **server.replies()})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None, uid=UID)
    _seed(tmp_path, buf, None, uid=other)
    settle(buf, _emitter(buf, clock), clock=clock)
    assert server.created == [str(other)]
    assert (tmp_path / "failed" / str(UID)).is_dir()


@pytest.mark.parametrize("ack", [
    {**event_ack(UID), "id": str(uuid.uuid4())},
    {**event_ack(UID), "clip_upload_url": f"https://evil.example/api/v1/edge/events/{UID}/clip"},
    {"detail": "bad"},
])
def test_invalid_ack_is_retried_then_rejected(http, tmp_path, clock, ack):
    http({POST: [FakeResponse(201, ack)]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, None)
    em = _emitter(buf, clock, max_invalid_acks=2)
    em.run_once("alerts")
    assert em.stats["invalid_acks"] == 1 and buf.get(UID)["alert_sent"] is False
    clock.now = buf.get(UID)["next_retry_at"]
    em.run_once("alerts")
    assert buf.get(UID) is None and em.stats["rejected"] == 1


def test_clip_put_streams_with_content_length_and_retries_404_via_post(http, tmp_path, clock, mp4):
    server = FakeApi()
    fake = http({PUT: [FakeResponse(404), server.put], POST: [server.post]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, mp4, acked=True)

    settle(buf, _emitter(buf, clock), clock=clock)
    assert fake.methods() == ["PUT", "POST", "PUT"]
    put_headers = fake.calls[-1][2]["headers"]
    assert put_headers["Content-Type"] == "video/mp4"
    assert put_headers["Content-Length"] == str(len(mp4))
    assert server.events[str(UID)]["clip"] == mp4
    assert len(buf) == 0


def test_redirect_on_put_never_follows_and_retries(http, tmp_path, clock, mp4):
    http({PUT: [FakeResponse(307, headers={"Location": "http://evil.local/x"})]})
    buf = EventBuffer(tmp_path, clock=clock)
    _seed(tmp_path, buf, mp4, acked=True)
    em = _emitter(buf, clock)
    assert em.run_once("clips")
    assert em.stats["redirects"] == 1 and buf.get(UID) is not None
