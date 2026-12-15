"""Exercise the real events_seq and two concurrent writers on a disposable schema."""
import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.models import Area, Base, Camera
from app.repositories import EventRepository
from app.util import utcnow


@pytest.fixture
def postgres():
    url = os.getenv("TEST_POSTGRES_URL") or os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to a PostgreSQL test database")
    schema = f"test_events_{uuid4().hex}"
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as conn:
            conn.execute(CreateSchema(schema))
        try:
            Base.metadata.create_all(engine)
            with Session(engine) as session, session.begin():
                area = Area(id=1, name="site")
                session.add(Camera(id=1, name="camera", area=area, stream_path="camera"))
            yield engine
        finally:
            with engine.begin() as conn:
                conn.execute(DropSchema(schema, cascade=True))
    finally:
        engine.dispose()


def create(repo, uid):
    assert repo.add_if_new(dict(id=uid, area_id=1, camera_id=1, detected_at=utcnow(),
                                confidence=.9, config_version=1))


@pytest.mark.parametrize("operation", ["create", "clip", "star"])
def test_writer_cannot_advance_sse_past_uncommitted_event(postgres, operation):
    first, second = uuid4(), uuid4()
    with Session(postgres) as a, Session(postgres) as b:
        writer, other = EventRepository(a), EventRepository(b)
        if operation != "create":
            create(writer, second)
            a.commit()
        cursor = other.latest_seq()
        create(writer, first)

        def write_second():
            if operation == "create":
                create(other, second)
            elif operation == "clip":
                other.set_clip(other.get(second), "clip.mp4", 100)
            else:
                other.set_starred(other.get(second), True)

        # A reader can poll while A is open. B must wait before it takes a sequence.
        b.execute(text("SET LOCAL lock_timeout = '250ms'"))
        assert other.list_since(cursor) == []
        with pytest.raises(OperationalError) as error:
            write_second()
        assert error.value.orig.sqlstate == "55P03"
        b.rollback()
        a.commit()
        write_second()
        b.commit()
        changes = writer.list_since(cursor)
        assert [row.id for row in changes] == [first, second]
        assert [row.id for row in writer.list_since(changes[0].seq)] == [second]


def test_acknowledgement_includes_clip_committed_after_initial_read(postgres):
    uid = uuid4()
    with Session(postgres, expire_on_commit=False) as a, Session(postgres) as b:
        operator, uploader = EventRepository(a), EventRepository(b)
        create(operator, uid)
        a.commit()
        event = operator.get(uid)
        assert event.clip_path is None
        uploader.set_clip(uploader.get(uid), "clip.mp4", 100)
        b.commit()
        clip_seq = uploader.latest_seq()
        operator.set_starred(event, True)
        a.commit()
        assert event.seq > clip_seq
        assert event.starred and event.clip_path == "clip.mp4"
