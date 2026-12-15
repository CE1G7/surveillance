"""In-process HTTP tests. Emulate only PostgreSQL's sequence on SQLite."""
from itertools import count
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.sqlite.base import SQLiteCompiler
from sqlalchemy.orm import sessionmaker

from app import deps, event_media
from app.config import get_settings
from app.models import Area, Base, Camera, Event, User
from app.repositories import EventRepository
from app.routers import edge, events, media
from app.security import create_access_token
from app.storage import get_storage
from app.util import utcnow


@pytest.fixture
def site(monkeypatch, tmp_path):
    for key in ("JWT_SECRET", "EDGE_API_KEY", "MEDIA_TOKEN_SECRET", "RTSP_ENCRYPTION_KEY"):
        monkeypatch.setenv(key, "test" * 10)
    monkeypatch.setenv("MEDIA_DIR", str(tmp_path))
    get_settings.cache_clear()
    get_storage.cache_clear()
    engine = create_engine(f"sqlite:///{tmp_path}/events.db", connect_args={"check_same_thread": False})
    seq = count(1)
    monkeypatch.setattr(SQLiteCompiler, "visit_sequence", lambda *a, **k: "(next_seq())")
    event.listen(engine, "connect", lambda db, _: db.create_function("next_seq", 0, seq.__next__))
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(events, "SessionLocal", sessions)
    monkeypatch.setattr(deps, "SessionLocal", sessions)
    monkeypatch.setattr(event_media, "SessionLocal", sessions)
    with sessions.begin() as s:
        area = Area(id=1, name="visible")
        s.add(User(id=1, name="operator", email="test@example.org", password_hash="", areas=[area]))
        s.add(Camera(id=1, area=area, name="test", stream_path="camera"))
    app = FastAPI()
    for module in (events, edge, media):
        app.include_router(module.router, prefix="/api/v1")
    try:
        with TestClient(app) as client:
            yield client, sessions
    finally:
        engine.dispose()
        get_settings.cache_clear()
        get_storage.cache_clear()


def insert(sessions, area=1):
    with sessions.begin() as s:
        row = Event(id=uuid4(), area_id=area, camera_id=1, detected_at=utcnow(),
                    confidence=.9, config_version=1)
        s.add(row)
        s.flush()
        return row.seq


def test_latest_seq(site):
    _, sessions = site
    with sessions() as session:
        assert EventRepository(session).latest_seq() == 0
    insert(sessions)
    last = insert(sessions, 2)
    with sessions() as session:
        assert EventRepository(session).latest_seq() == last


@pytest.mark.parametrize("existing", [False, True])
def test_stream_without_cursor_then_reconnect(site, monkeypatch, existing):
    client, sessions = site
    path = "/api/v1/events/stream"
    assert client.get(path).status_code == 401
    client.headers["Authorization"] = "Bearer " + create_access_token(1)[0]
    if existing:
        insert(sessions)

    # Close after exactly one real database poll. Insert after the initial cursor.
    checks = []
    async def disconnected(request):
        if checks:
            return True
        checks.extend([insert(sessions, 2), insert(sessions)])
        return False

    monkeypatch.setattr(Request, "is_disconnected", disconnected)
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("event: event") == 1
    assert f"id: {checks[-1]}\n" in response.text
    last = checks[-1]
    between = insert(sessions)
    checks.clear()
    response = client.get(path, headers={"Last-Event-ID": str(last)})
    assert [int(line[4:]) for line in response.text.splitlines() if line.startswith("id: ")] == [between, checks[-1]]
    assert '"area_id":2' not in response.text


def test_edge_replay_and_media_range(site):
    client, sessions = site
    uid = uuid4()
    path = f"/api/v1/edge/events/{uid}"
    body = dict(camera_id=1, detected_at=utcnow().isoformat(), confidence=.9, config_version=1)
    assert client.post(path, json=body).status_code == 401
    client.headers["X-Edge-Key"] = "test" * 10
    first = client.post(path, json=body)
    assert first.status_code == 201 and first.json()["created"]
    assert not first.json()["has_clip"]
    clip = first.json()["clip_upload_url"]
    assert clip == path + "/clip"
    for _ in range(2):
        result = client.put(clip, content=b"0123456789", headers={"Content-Type": "video/mp4"})
        assert result.status_code == 200 and result.json() == {"id": str(uid), "size_bytes": 10}
    replay = client.post(path, json={**body, "confidence": .2})
    assert replay.status_code == 200 and not replay.json()["created"] and replay.json()["has_clip"]
    with sessions() as s:
        rows = EventRepository(s).list_since(0)
        assert len(rows) == 1 and rows[0].confidence == .9 and rows[0].seq > 1
    client.headers["Authorization"] = "Bearer " + create_access_token(1)[0]
    link = client.get(f"/api/v1/events/{uid}").json()["clip_url"]
    part = client.get(link, headers={"Range": "bytes=3-5"})
    assert part.status_code == 206 and part.content == b"345"
    assert part.headers["content-range"] == "bytes 3-5/10"
