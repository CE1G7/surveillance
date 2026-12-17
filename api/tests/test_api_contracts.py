import asyncio
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to run PostgreSQL integration tests")
class ApiContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        resources = ExitStack()
        cls.addClassCleanup(resources.close)
        url = make_url(os.environ["TEST_DATABASE_URL"])
        schema = f"contract_{uuid4().hex}"
        engine = create_engine(url)
        resources.callback(engine.dispose)
        with engine.begin() as connection:
            connection.execute(CreateSchema(schema))

        def drop_schema():
            with engine.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True))

        resources.callback(drop_schema)
        cls.media_dir = resources.enter_context(TemporaryDirectory())
        resources.enter_context(patch.dict(os.environ, {
            "POSTGRES_USER": url.username or "",
            "POSTGRES_PASSWORD": url.password or "",
            "POSTGRES_HOST": url.host or "localhost",
            "POSTGRES_PORT": str(url.port or 5432),
            "POSTGRES_DB": url.database or "",
            "PGOPTIONS": f"-c search_path={schema}",
            "JWT_SECRET": "integration-test-secret-for-access-tokens",
            "MEDIA_TOKEN_SECRET": "integration-test-secret-for-media-tokens",
            "EDGE_API_KEY": "integration-test-edge-key",
            "RTSP_ENCRYPTION_KEY": Fernet.generate_key().decode(),
            "MEDIA_DIR": cls.media_dir,
            "API_PREFIX": "/api/v1",
        }))
        from app.main import app

        cls.client = resources.enter_context(TestClient(app))
        cls.edge = {"X-Edge-Key": os.environ["EDGE_API_KEY"]}

    def setUp(self):
        from app.db import SessionLocal
        from app.enums import Role
        from app.models import User
        from app.security import create_access_token, hash_password

        self.tag = uuid4().hex[:8]
        self.admin_email = f"admin-{self.tag}@example.com"
        with SessionLocal.begin() as session:
            admin = User(email=self.admin_email, name="Test admin", role=Role.admin,
                         password_hash=hash_password("test-password"))
            session.add(admin)
            session.flush()
            self.admin_id = admin.id
        self.admin = {"Authorization": f"Bearer {create_access_token(self.admin_id)[0]}"}

    def request(self, method, path, status=200, *, headers=None, **options):
        response = self.client.request(method, f"/api/v1{path}", headers=self.admin if headers is None else headers,
                                       **options)
        self.assertEqual(response.status_code, status, response.text)
        return response

    def create_area(self):
        return self.request("POST", "/areas", 201, json={"name": f" Yard {self.tag} "}).json()

    def create_camera(self, area_id):
        return self.request("POST", "/cameras", 201, json={
            "name": "Gate", "area_id": area_id, "rtsp_url": "rtsp://user:password@camera.example/gate",
            "zones": [{"name": "Perimeter", "polygon": [[0, 0], [1, 0], [1, 1]]}],
        }).json()

    def create_operator(self, area_id):
        from app.security import create_access_token

        user = self.request("POST", "/users", 201, json={
            "email": f"operator-{self.tag}@example.com", "name": "Gate operator",
            "password": "test-password", "area_ids": [area_id],
        }).json()
        return user, {"Authorization": f"Bearer {create_access_token(user['id'])[0]}"}

    def ingest(self, event_id, camera_id, *, snapshot=None, status=201, **overrides):
        return self.request("POST", f"/edge/events/{event_id}", status, headers=self.edge, json={
            "camera_id": camera_id, "detected_at": "2026-12-01T10:00:00Z", "confidence": 0.8,
            "config_version": 0, "snapshot_base64": snapshot, **overrides,
        }).json()

    def test_admin_retention(self):
        path = "/admin/retention"
        initial = self.request("GET", path).json()
        self.assertEqual(initial, {"retention_days": 7})
        _, operator = self.create_operator(self.create_area()["id"])
        self.request("GET", path, 403, headers=operator)
        self.request("PATCH", path, 403, headers=operator, json=initial)
        for bad in (0, 366, 1.5, True, "7", None):
            self.request("PATCH", path, 422, json={"retention_days": bad})
        version = self.request("GET", "/admin/edge-config").json()["version"]
        update = {"retention_days": 365}
        self.addCleanup(self.request, "PATCH", path, json=initial)
        for _ in range(2):
            self.assertEqual(self.request("PATCH", path, json=update).json(), update)
        self.assertEqual(self.request("GET", path).json(), update)
        edge = self.request("GET", "/edge/config", headers=self.edge).json()
        self.assertEqual(edge["retention_days"], 365)
        self.assertEqual(edge["version"], version + 1)
        logs = self.request("GET", "/admin/audit-logs", params={
            "action": "retention_updated", "user_id": self.admin_id,
        }).json()
        self.assertEqual(logs["total"], 1)
        self.assertIn("7 to 365", logs["items"][0]["detail"])

    def test_retention_cleanup(self):
        from sqlalchemy import func, select

        from app.db import SessionLocal
        from app.models import Event
        from app.retention import RETENTION_LOCK, purge_batch
        from app.storage import get_storage

        now = datetime(2020, 1, 10, tzinfo=timezone.utc)
        camera = self.create_camera(self.create_area()["id"])
        expired, boundary, recent = uuid4(), uuid4(), uuid4()
        for event_id, days in ((expired, 8), (boundary, 7), (recent, 6)):
            self.ingest(event_id, camera["id"], detected_at=(now - timedelta(days=days)).isoformat(),
                        snapshot=None if event_id == boundary else "Zmlyc3Q=")
        self.request("PUT", f"/edge/events/{expired}/clip", content=b"clip",
                     headers={**self.edge, "Content-Type": "video/mp4"})
        storage = get_storage()
        with SessionLocal.begin() as session:
            old = session.get(Event, expired)
            old.starred = True
            files = [storage.path(old.snapshot_path), storage.path(old.clip_path)]
            shared = session.get(Event, recent).snapshot_path
            session.get(Event, boundary).snapshot_path = shared
            session.scalar(select(func.pg_advisory_xact_lock(RETENTION_LOCK)))
            self.assertIsNone(purge_batch(now))
            self.assertTrue(all(path.exists() for path in files))

        with patch("app.retention.BATCH_SIZE", 1), patch.object(Path, "unlink", side_effect=PermissionError), \
                self.assertLogs("app.retention", level="ERROR"):
            cursor = purge_batch(now)
            self.assertIsNotNone(cursor)
            purge_batch(now, cursor)
        self.request("GET", f"/events/{expired}")
        self.request("GET", f"/events/{boundary}", 404)
        self.assertTrue(storage.path(shared).exists())
        self.assertTrue(self.request("GET", "/admin/audit-logs?action=retention_cleanup_failed").json()["total"])

        files[0].unlink()  # A retry must tolerate an already missing file.
        purge_batch(now)
        purge_batch(now)
        self.request("GET", f"/events/{expired}", 404)
        self.assertFalse(any(path.exists() for path in files))
        self.request("GET", f"/events/{recent}")
        self.addCleanup(self.request, "PATCH", "/admin/retention", json={"retention_days": 7})
        self.request("PATCH", "/admin/retention", json={"retention_days": 1})
        purge_batch(now)
        self.request("GET", f"/events/{recent}", 404)
        self.assertFalse(storage.path(shared).exists())
        self.assertTrue(self.request("GET", "/admin/audit-logs?action=retention_cleanup").json()["total"])

    def test_admin_audit_log(self):
        area = self.create_area()
        _, operator = self.create_operator(area["id"])
        path = "/admin/audit-logs"
        for route in (path, f"{path}/actions"):
            self.request("GET", route, 403, headers=operator)
        self.assertIn("area_created", self.request("GET", f"{path}/actions").json())

        params = {"user_id": self.admin_id, "limit": 1}
        first = self.request("GET", path, params=params).json()
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["items"][0]["action"], "user_created")
        self.assertIsNone(first["items"][0]["area_id"])
        second = self.request("GET", path, params={**params, "page": 2}).json()
        entry = second["items"][0]
        self.assertEqual(entry["action"], "area_created")
        filters = {**params, "area_id": area["id"], "action": "area_created", "from": entry["timestamp"]}
        self.assertEqual(self.request("GET", path, params=filters).json()["items"], [entry])
        for mismatch in ({"action": "login"}, {"area_id": -1}, {"to": entry["timestamp"]}):
            self.assertEqual(self.request("GET", path, params={**filters, **mismatch}).json()["total"], 0)

    def test_admin_crud_filters_and_permissions(self):
        area = self.create_area()
        camera = self.create_camera(area["id"])
        operator, operator_auth = self.create_operator(area["id"])
        self.assertEqual(area["name"], f"Yard {self.tag}")
        users = self.request("GET", f"/users?area_id={area['id']}&role=operator").json()
        self.assertEqual([user["id"] for user in users], [operator["id"]])
        self.assertEqual(self.request("GET", f"/users?area_id={area['id']}&role=admin").json(), [])
        self.assertTrue(any(user["id"] == self.admin_id for user in self.request("GET", "/users").json()))
        self.request("GET", "/users", 403, headers=operator_auth)
        self.assertIsNone(self.request("GET", f"/cameras/{camera['id']}", headers=operator_auth).json()["rtsp_url"])
        self.assertEqual(self.request("GET", "/areas", headers=operator_auth).json()[0]["camera_ids"], [camera["id"]])
        camera["enabled"] = False
        saved = self.request("PUT", f"/cameras/{camera['id']}", json=camera).json()
        self.assertEqual(saved["zones"], camera["zones"])
        self.request("GET", f"/media/streams/{camera['id']}", 404, headers=operator_auth)
        config = self.request("GET", "/edge/config", headers=self.edge)
        self.request("GET", "/edge/config", 304, headers={**self.edge, "If-None-Match": config.headers["etag"]})
        self.request("POST", "/edge/heartbeat", headers=self.edge, json={"cameras": []})
        self.request("DELETE", f"/areas/{area['id']}", 409)
        self.request("DELETE", f"/cameras/{camera['id']}", 204)
        self.request("DELETE", f"/areas/{area['id']}", 204)
        self.assertEqual(self.request("GET", f"/users/{operator['id']}").json()["area_ids"], [])
        self.request("DELETE", f"/users/{operator['id']}", 204)

    def test_request_validation_and_legacy_response_contract(self):
        area = self.create_area()
        payload = {"name": "Gate", "area_id": area["id"], "rtsp_url": "rtsp://camera.example"}
        self.request("POST", "/cameras", 422, json={**payload, "name": " "})
        self.request("POST", "/cameras", 422, json={**payload, "name": "x" * 201})
        invalid_url = self.request("POST", "/cameras", 422, json={**payload, "rtsp_url": "http://secret@camera.example"})
        self.assertNotIn("secret", invalid_url.text)
        zone = {"id": "same", "name": "Perimeter", "polygon": [[0, 0], [1, 0], [1, 1]]}
        self.request("POST", "/cameras", 422, json={**payload, "zones": [zone, zone]})
        self.request("POST", "/cameras", 422, json={**payload, "zones": [{**zone, "polygon": [[0, 0], [0.5, 0.5], [1, 1]]}]})
        self.request("POST", "/cameras", 422, json={**payload, "zones": [{**zone, "polygon": [[0, 0], [1.1, 0], [1, 1]]}]})
        camera = self.create_camera(area["id"])
        self.ingest(uuid4(), camera["id"], status=422, detected_at="2026-12-01T10:00:00")
        self.ingest(uuid4(), camera["id"], status=422, bbox={"x": 0.9, "y": 0, "w": 0.5, "h": 1})
        self.ingest(uuid4(), camera["id"], status=422, zone_id="x" * 65)
        from app.db import SessionLocal
        from app.models import Camera

        with SessionLocal.begin() as session:
            session.get(Camera, camera["id"]).zones = [{"id": None, "name": "", "polygon": []}]
        legacy = self.request("GET", f"/cameras/{camera['id']}").json()
        self.assertEqual(legacy["zones"][0]["polygon"], [])
        schema = self.client.get("/openapi.json").json()
        users = schema["paths"]["/api/v1/users"]["get"]
        self.assertEqual(users["responses"]["200"]["content"]["application/json"]["schema"]["type"], "array")
        self.assertIn("has_clip", {p["name"] for p in schema["paths"]["/api/v1/events"]["get"]["parameters"]})

    def test_admin_edge_config_permissions_validation_and_sync(self):
        from sqlalchemy import select

        from app.db import SessionLocal
        from app.models import AuditLog

        path = "/admin/edge-config"
        operator, operator_auth = self.create_operator(self.create_area()["id"])
        self.request("GET", path, 401, headers=self.edge)
        self.request("GET", path, 403, headers=operator_auth)
        self.request("PATCH", path, 403, headers=operator_auth, json={"detection": {"confidence_threshold": 0.7}})
        initial = self.request("GET", path).json()
        self.assertEqual(set(initial), {"version", "detection", "updated_at"})
        for invalid in (
            {"retention_days": 10},
            {"detection": {"confidence_threshold": 1.01}},
            {"detection": {"confidence_threshold": None}},
            {"detection": {"cooldown_seconds": -1}},
            {"detection": {"min_frames": 0}},
            {"detection": {"min_frames": 1.5}},
        ):
            self.request("PATCH", path, 422, json=invalid)
        self.assertEqual(self.request("PATCH", path, json={}).json(), initial)

        old_edge = self.request("GET", "/edge/config", headers=self.edge)
        update = {"detection": {"confidence_threshold": 0.73}}
        saved = self.request("PATCH", path, json=update).json()
        self.assertEqual(saved["version"], initial["version"] + 1)
        self.assertEqual(saved["detection"], initial["detection"] | update["detection"])
        self.assertNotEqual(saved["updated_at"], initial["updated_at"])
        self.assertEqual(self.request("PATCH", path, json=update).json(), saved)
        changed_heartbeat = self.request("POST", "/edge/heartbeat", headers=self.edge, json={
            "config_version": initial["version"],
        }).json()
        self.assertTrue(changed_heartbeat["config_changed"])
        self.assertEqual(changed_heartbeat["latest_config_version"], saved["version"])
        edge = self.request("GET", "/edge/config", headers={**self.edge, "If-None-Match": old_edge.headers["etag"]})
        self.assertEqual(edge.json()["detection"], saved["detection"])
        self.request("GET", "/edge/config", 304, headers={**self.edge, "If-None-Match": edge.headers["etag"]})
        with SessionLocal() as session:
            audit = list(session.scalars(select(AuditLog).where(
                AuditLog.action == "edge_config_updated", AuditLog.user_id == self.admin_id,
            )))
            self.assertEqual(len(audit), 1)
            self.assertIn("confidence_threshold", audit[0].detail)
        self.request("DELETE", f"/users/{operator['id']}", 204)

    def test_parallel_edge_config_patches_preserve_other_fields(self):
        path = "/admin/edge-config"
        initial = self.request("GET", path).json()
        updates = [{"cooldown_seconds": 9}, {"min_frames": 5}]

        def patch_detection(update):
            return self.request("PATCH", path, json={"detection": update}).json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(patch_detection, updates))
        self.assertEqual(sorted(result["version"] for result in results), [initial["version"] + 1, initial["version"] + 2])
        self.assertEqual(self.request("GET", path).json()["detection"], initial["detection"] | updates[0] | updates[1])

    def test_shared_edge_status_visibility_and_sync(self):
        from datetime import timedelta

        from app.config import get_settings
        from app.db import SessionLocal
        from app.models import EdgeHeartbeat
        from app.util import utcnow

        path = "/edge-status"
        with SessionLocal.begin() as session:
            heartbeat = session.get(EdgeHeartbeat, 1)
            if heartbeat is not None:
                session.delete(heartbeat)
        area = self.create_area()
        other_area = self.request("POST", "/areas", 201, json={"name": f"Other {self.tag}"}).json()
        _, operator = self.create_operator(area["id"])
        self.request("GET", path, 401, headers=self.edge)
        empty = self.request("GET", path, headers=operator).json()
        self.assertEqual(empty, {"online": False, "last_heartbeat": None, "uptime_seconds": None, "cameras": []})
        initial = self.request("GET", path).json()
        version = initial["configuration"]["server_version"]
        self.assertEqual(initial["configuration"]["sync_status"], "unknown")
        self.assertIsNone(initial["configuration"]["device_version"])
        camera = self.create_camera(area["id"])
        other_camera = self.create_camera(other_area["id"])
        version += 2
        camera_flags = [{"camera_id": row["id"], "streaming": True} for row in (camera, other_camera)]

        def beat(config_version, uptime=None):
            self.request("POST", "/edge/heartbeat", headers=self.edge, json={
                "config_version": config_version, "uptime_seconds": uptime, "cameras": camera_flags,
            })
            return self.request("GET", path).json()

        missing_version = beat(None)
        self.assertTrue(missing_version["online"])
        self.assertIsNone(missing_version["uptime_seconds"])
        self.assertEqual(missing_version["configuration"]["sync_status"], "unknown")
        self.assertEqual(beat(0)["configuration"]["sync_status"], "unknown")
        pending = beat(version - 1, 120)
        self.assertEqual(pending["configuration"]["sync_status"], "pending")
        self.assertEqual(pending["configuration"]["device_version"], version - 1)
        self.assertEqual(pending["uptime_seconds"], 120)
        synced = beat(version, 150)
        self.assertEqual(synced["configuration"]["sync_status"], "in_sync")
        self.assertTrue({camera["id"], other_camera["id"]} <= {row["camera_id"] for row in synced["cameras"]})
        visible = self.request("GET", path, headers=operator).json()
        self.assertNotIn("configuration", visible)
        self.assertEqual(visible["cameras"], [{
            "camera_id": camera["id"], "area_id": area["id"], "name": camera["name"], "streaming": True,
        }])
        self.assertTrue(self.request("GET", f"/areas/{area['id']}/status", headers=operator).json()["edge_online"])

        with SessionLocal.begin() as session:
            session.get(EdgeHeartbeat, 1).received_at = utcnow() - timedelta(
                seconds=get_settings().edge_offline_after_seconds + 1,
            )
        offline = self.request("GET", path).json()
        self.assertFalse(offline["online"])
        self.assertIsNone(offline["uptime_seconds"])
        self.assertIsNotNone(offline["last_heartbeat"])
        self.assertTrue(all(row["streaming"] is None for row in offline["cameras"]))
        self.assertEqual(offline["configuration"]["sync_status"], "offline")

    def test_clip_filter_and_concurrent_media_retries(self):
        area = self.create_area()
        camera = self.create_camera(area["id"])
        event_id, newer_id = uuid4(), uuid4()
        with ThreadPoolExecutor(max_workers=2) as pool:
            def post_snapshot(snapshot):
                return self.client.post(f"/api/v1/edge/events/{event_id}", headers=self.edge, json={
                    "camera_id": camera["id"], "detected_at": "2026-12-01T10:00:00Z",
                    "confidence": 0.8, "config_version": 0, "snapshot_base64": snapshot,
                })

            first, second = list(pool.map(post_snapshot, ["Zmlyc3Q=", "c2Vjb25k"]))
        self.assertEqual(sorted([first.status_code, second.status_code]), [200, 201])
        event = self.request("GET", f"/events/{event_id}").json()
        self.assertEqual(self.client.get(event["snapshot_url"]).content, b"first" if first.status_code == 201 else b"second")
        self.assertEqual(len(list(Path(self.media_dir).glob(f"snapshots/{event_id}-*"))), 1)
        self.ingest(newer_id, camera["id"], detected_at="2026-12-01T11:00:00Z")
        for clip in [b"first clip", b"second clip"]:
            self.request("PUT", f"/edge/events/{event_id}/clip", content=clip,
                         headers={**self.edge, "Content-Type": "video/mp4"})
        self.assertEqual(len(list(Path(self.media_dir).glob(f"clips/{event_id}-*"))), 1)
        result = self.request("GET", f"/events?camera_id={camera['id']}&has_clip=true&limit=1").json()
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["id"], str(event_id))
        self.assertEqual(self.client.get(result["items"][0]["clip_url"]).content, b"second clip")
        self.assertGreater(result["items"][0]["seq"], event["seq"])
        self.assertEqual(self.request("GET", f"/events?camera_id={camera['id']}&has_clip=false").json()["items"][0]["id"],
                         str(newer_id))
        self.request("DELETE", f"/cameras/{camera['id']}", 409)

    def test_clip_download(self):
        from app.serializers import media_url

        area = self.create_area()
        camera = self.create_camera(area["id"])
        operator, auth = self.create_operator(area["id"])
        event_id = uuid4()
        self.ingest(event_id, camera["id"])
        clip = b"original clip"
        self.request("PUT", f"/edge/events/{event_id}/clip", content=clip,
                     headers={**self.edge, "Content-Type": "video/mp4"})
        url = self.request("GET", f"/events/{event_id}", headers=auth).json()["clip_url"]
        download = f"{url}&download=true"
        response = self.client.get(download)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, clip)
        self.assertEqual(response.headers["content-disposition"],
                         f'attachment; filename="camera-{camera["id"]}_2026-12-01_10-00-00.mp4"')
        resumed = self.client.get(download, headers={"Range": "bytes=3-"})
        self.assertEqual(resumed.status_code, 206)
        self.assertEqual(resumed.content, clip[3:])
        playback = self.client.get(url)
        self.assertEqual(playback.content, clip)
        self.assertNotIn("content-disposition", playback.headers)

        other = self.request("POST", "/areas", 201, json={"name": f"Other {self.tag}"}).json()
        hidden = uuid4()
        self.ingest(hidden, self.create_camera(other["id"])["id"])
        self.request("PUT", f"/edge/events/{hidden}/clip", content=clip,
                     headers={**self.edge, "Content-Type": "video/mp4"})
        forbidden = media_url("clip", hidden, operator["id"])
        self.assertEqual(self.client.get(f"{forbidden}&download=true").status_code, 404)
        self.request("GET", f"/media/clips/{event_id}?download=true", 401)

        logs = self.request("GET", "/admin/audit-logs", params={"user_id": operator["id"]}).json()["items"]
        self.assertEqual([entry["action"] for entry in logs], ["clip_viewed", "clip_downloaded"])
        self.assertEqual(logs[1]["area_id"], area["id"])
        self.assertEqual(logs[1]["detail"], f"event {event_id}, camera {camera['id']}")

    def test_event_acknowledgement_audit(self):
        area = self.create_area()
        camera = self.create_camera(area["id"])
        operator, auth = self.create_operator(area["id"])
        event_id = uuid4()
        self.ingest(event_id, camera["id"])
        path = f"/events/{event_id}/star"
        for method, headers, expected in (("PUT", auth, True), ("DELETE", self.admin, False)):
            for _ in range(2):
                self.assertEqual(self.request(method, path, headers=headers).json()["starred"], expected)

        other = self.request("POST", "/areas", 201, json={"name": f"Other {self.tag}"}).json()
        hidden = uuid4()
        self.ingest(hidden, self.create_camera(other["id"])["id"])
        self.request("PUT", f"/events/{hidden}/star", 404, headers=auth)

        for action, actor in (("event_acknowledged", operator["id"]), ("event_unacknowledged", self.admin_id)):
            logs = self.request("GET", "/admin/audit-logs", params={"action": action, "user_id": actor}).json()
            self.assertEqual(logs["total"], 1)
            entry = logs["items"][0]
            self.assertEqual(entry["area_id"], area["id"])
            self.assertEqual(entry["detail"], f"event {event_id}, camera {camera['id']}")

    def test_min_confidence_filters_before_pagination(self):
        camera = self.create_camera(self.create_area()["id"])
        for confidence in (0.8, 0.9, 0.5):
            self.ingest(uuid4(), camera["id"], confidence=confidence)
        params = {"camera_id": camera["id"], "limit": 1, "min_confidence": 0.8}
        for page, expected in enumerate((0.9, 0.8), start=1):
            result = self.request("GET", "/events", params={**params, "page": page}).json()
            self.assertEqual(result["total"], 2)
            self.assertEqual([event["confidence"] for event in result["items"]], [expected])
        for threshold, total in ((0, 3), (0.85, 1), (1, 0)):
            result = self.request("GET", "/events", params={**params, "min_confidence": threshold}).json()
            self.assertEqual(result["total"], total)
        for invalid in (-0.1, 1.1):
            self.request("GET", "/events", 422, params={"min_confidence": invalid})

    def test_latest_per_camera(self):
        area = self.create_area()
        _, operator = self.create_operator(area["id"])
        camera = self.create_camera(area["id"])
        other_area = self.request("POST", "/areas", 201, json={"name": f"Other {self.tag}"}).json()
        other = self.create_camera(other_area["id"])
        first, latest, hidden = uuid4(), uuid4(), uuid4()
        self.ingest(first, camera["id"])
        self.ingest(latest, camera["id"], snapshot="Zmlyc3Q=")
        self.ingest(uuid4(), camera["id"], detected_at="2026-12-01T09:00:00Z")
        self.ingest(hidden, other["id"])
        path = "/events/latest-per-camera"
        visible = self.request("GET", path, headers=operator).json()
        self.assertEqual([event["id"] for event in visible], [str(latest)])
        self.assertEqual(self.client.get(visible[0]["snapshot_url"]).content, b"first")
        ids = {event["id"] for event in self.request("GET", path).json()}
        self.assertTrue({str(latest), str(hidden)} <= ids)
        self.assertNotIn(str(first), ids)

    def test_failed_media_writes_leave_no_candidate_file(self):
        from app.repositories.events import EventRepository

        camera = self.create_camera(self.create_area()["id"])
        event_id = uuid4()
        with patch.object(EventRepository, "add_if_new", side_effect=RuntimeError("database write failed")):
            with self.assertRaisesRegex(RuntimeError, "database write failed"):
                self.ingest(event_id, camera["id"], snapshot="Zmlyc3Q=")
        self.assertEqual(list(Path(self.media_dir).glob(f"snapshots/{event_id}-*")), [])
        self.request("GET", f"/events/{event_id}", 404)
        self.ingest(event_id, camera["id"])
        upload_headers = {**self.edge, "Content-Type": "video/mp4"}
        self.request("PUT", f"/edge/events/{event_id}/clip", content=b"original clip", headers=upload_headers)
        with patch.object(EventRepository, "set_clip", side_effect=RuntimeError("database write failed")):
            with self.assertRaisesRegex(RuntimeError, "database write failed"):
                self.request("PUT", f"/edge/events/{event_id}/clip", content=b"failed clip", headers=upload_headers)
        self.assertEqual(len(list(Path(self.media_dir).glob(f"clips/{event_id}-*"))), 1)
        event = self.request("GET", f"/events/{event_id}").json()
        self.assertEqual(self.client.get(event["clip_url"]).content, b"original clip")

    def test_migrations_match_orm_metadata(self):
        from alembic import command
        from app.db import migration_config

        command.check(migration_config())

    def test_sse_without_cursor_and_permission_changes(self):
        from app.deps import StreamIdentity
        from app.routers.events import _latest_seq, _poll, stream_events
        from app.util import utcnow

        class ConnectedRequest:
            async def is_disconnected(self):
                return False

        async def next_stream_message(event_id, camera_id):
            identity = StreamIdentity(self.admin_id, int(utcnow().timestamp()) + 10)
            response = await stream_events(ConnectedRequest(), identity)
            iterator = response.body_iterator
            try:
                self.assertEqual(await anext(iterator), "retry: 3000\n\n")
                self.ingest(event_id, camera_id)
                self.assertIn(str(event_id), await asyncio.wait_for(anext(iterator), 3))
            finally:
                await iterator.aclose()

        area = self.create_area()
        camera = self.create_camera(area["id"])
        operator, _ = self.create_operator(area["id"])
        start = _latest_seq()
        event_id = uuid4()
        asyncio.run(next_stream_message(event_id, camera["id"]))
        self.assertIn(str(event_id), _poll(start, operator["id"])[0][1])
        operator["area_ids"] = []
        self.request("PUT", f"/users/{operator['id']}", json=operator)
        self.assertEqual(_poll(start, operator["id"]), [])
        self.request("DELETE", f"/users/{operator['id']}", 204)
        self.assertIsNone(_poll(start, operator["id"]))

    def test_sse_closes_when_access_token_expires(self):
        from app.deps import StreamIdentity
        from app.routers.events import stream_events

        async def read_expired_stream():
            response = await stream_events(None, StreamIdentity(self.admin_id, 0), last_event_id=0)
            return [message async for message in response.body_iterator]

        self.assertEqual(asyncio.run(read_expired_stream()), ["retry: 3000\n\n"])

    def test_refresh_token_rotates_once_under_concurrency(self):
        pair = self.request("POST", "/auth/login", headers={}, json={
            "email": self.admin_email, "password": "test-password",
        }).json()
        with ThreadPoolExecutor(max_workers=2) as pool:
            def refresh(_):
                return self.client.post("/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]})

            responses = list(pool.map(refresh, range(2)))
        self.assertEqual(sorted(response.status_code for response in responses), [200, 401])
        new_pair = next(response.json() for response in responses if response.status_code == 200)
        self.request("POST", "/auth/refresh", 401, headers={}, json={"refresh_token": new_pair["refresh_token"]})
