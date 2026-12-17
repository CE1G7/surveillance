"""Unit tests for the simplified per-UUID disk-backed EventBuffer."""
import base64
import uuid

from conftest import make_jpeg
from eventbuffer import MANIFEST, EventBuffer, valid_upload_url

BODY = {
    "camera_id": 1, "detected_at": "2026-12-17T15:00:00+00:00", "confidence": 0.9,
    "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}, "zone_id": "z1",
    "config_version": 2, "snapshot_base64": None,
}


def test_create_alert_persists_manifest_and_snapshot_and_recovers(tmp_path, clock):
    uid = uuid.uuid4()
    snap = make_jpeg(7)
    buf = EventBuffer(tmp_path, clock=clock)
    buf.create_alert(uid, BODY, snap)

    assert buf.ids() == [uid]
    entry = buf.get(uid)
    assert entry["alert_sent"] is False and entry["clip_ready"] is False
    payload = buf.load_alert_payload(uid)
    assert base64.b64decode(payload["snapshot_base64"]) == snap

    # Simulate restart + orphan .tmp cleanup
    (tmp_path / str(uid) / "manifest.json.tmp").write_bytes(b"half")
    reopened = EventBuffer(tmp_path, clock=clock)
    assert reopened.ids() == [uid]
    assert not list((tmp_path / str(uid)).glob("*.tmp"))
    assert reopened.get(uid)["payload"] == BODY


def test_two_phase_ordering_alert_then_clip_and_clip_then_alert(tmp_path, clock, mp4):
    # Case 1: alert ack arrives before clip is attached
    buf = EventBuffer(tmp_path, clock=clock)
    u1 = uuid.uuid4()
    buf.create_alert(u1, BODY)
    a1 = buf.next_alert()
    assert a1["id"] == str(u1) and buf.next_alert() is None  # in-flight exclusion
    buf.mark_alert_sent(u1, f"/api/v1/edge/events/{u1}/clip", has_clip=False)
    assert buf.next_clip() is None

    mp4_tmp = tmp_path / "u1.mp4"
    mp4_tmp.write_bytes(mp4)
    assert buf.attach_clip(u1, mp4_tmp) and not mp4_tmp.exists()
    c1 = buf.next_clip()
    assert c1["id"] == str(u1) and buf.clip_path(u1).read_bytes() == mp4
    buf.mark_clip_sent(u1)
    assert buf.get(u1) is None and not (tmp_path / str(u1)).exists()

    # Case 2: clip attached before alert ack; server already has clip -> deletes immediately
    u2 = uuid.uuid4()
    buf.create_alert(u2, BODY)
    mp4_tmp2 = tmp_path / "u2.mp4"
    mp4_tmp2.write_bytes(mp4)
    assert buf.attach_clip(u2, mp4_tmp2)
    assert buf.next_clip() is None  # waits for alert_sent
    assert buf.next_alert()["id"] == str(u2)
    buf.mark_alert_sent(u2, f"/api/v1/edge/events/{u2}/clip", has_clip=True)
    assert buf.get(u2) is None and not (tmp_path / str(u2)).exists()


def test_attach_clip_on_missing_entry_cleans_up_temp_mp4(tmp_path, clock, mp4):
    buf = EventBuffer(tmp_path, clock=clock)
    orphan = tmp_path / "orphan.mp4"
    orphan.write_bytes(mp4)
    assert buf.attach_clip(uuid.uuid4(), orphan) is False
    assert not orphan.exists()


def test_eviction_when_over_max_events(tmp_path, clock):
    buf = EventBuffer(tmp_path, max_events=2, clock=clock)
    u1, u2, u3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    buf.create_alert(u1, BODY)
    clock.advance(1)
    buf.create_alert(u2, BODY)
    clock.advance(1)
    buf.create_alert(u3, BODY)
    assert buf.ids() == [u2, u3] and buf.stats["evicted"] == 1
    assert not (tmp_path / str(u1)).exists()


def test_reschedule_move_to_failed_and_corrupt_recovery(tmp_path, clock):
    buf = EventBuffer(tmp_path, clock=clock)
    u1, u2 = uuid.uuid4(), uuid.uuid4()
    buf.create_alert(u1, BODY)
    clock.advance(1.0)
    buf.create_alert(u2, BODY)

    assert buf.next_alert()["id"] == str(u1)
    buf.reschedule(u1, 10.0, "timeout")
    assert buf.get(u1)["attempts"] == 1
    assert buf.next_alert()["id"] == str(u2)  # u1 backed off, u2 proceeds
    buf.move_to_failed(u2, "HTTP 422")
    assert (tmp_path / "failed" / str(u2) / MANIFEST).is_file()
    assert buf.ids() == [u1]

    clock.advance(10.0)
    assert buf.next_alert()["id"] == str(u1)

    # Corrupt directory is isolated on restart without blocking valid entries
    bad = tmp_path / str(uuid.uuid4())
    bad.mkdir()
    (bad / MANIFEST).write_text("{corrupt")
    reopened = EventBuffer(tmp_path, clock=clock)
    assert reopened.ids() == [u1]
    assert (tmp_path / "failed" / bad.name).is_dir()


def test_valid_upload_url_rejects_external_hosts():
    uid = uuid.uuid4()
    assert valid_upload_url(f"/api/v1/edge/events/{uid}/clip", uid)
    assert not valid_upload_url(f"https://evil.example/api/v1/edge/events/{uid}/clip", uid)
    assert not valid_upload_url(f"//evil.example/api/v1/edge/events/{uid}/clip", uid)
    assert not valid_upload_url(f"/api/v1/edge/events/{uuid.uuid4()}/clip", uid)
