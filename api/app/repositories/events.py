from collections.abc import Collection, Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models import Event
from app.repositories.base import Repository, paginate


def _filter_areas(stmt, area_ids: Collection[int] | None):
    # None = no restriction (admin); an empty collection matches nothing.
    return stmt if area_ids is None else stmt.where(Event.area_id.in_(area_ids))


class EventRepository(Repository[Event]):
    model = Event

    def add_if_new(self, values: dict) -> bool:
        """Insert an event sent by the edge device. Returns True if it was created, False if an event
        with that id already exists (a retry after a network outage), without raising or poisoning the
        transaction. `values` holds the Event columns: id, camera_id, area_id (taken from the camera),
        detected_at, confidence, config_version, ... Event.seq and received_at are filled in by the
        database/column defaults. PostgreSQL only (INSERT ... ON CONFLICT DO NOTHING)."""
        stmt = pg_insert(Event).values(**values).on_conflict_do_nothing(index_elements=["id"]).returning(Event.id)
        return self.session.execute(stmt).scalar_one_or_none() is not None

    def list_page(
        self,
        page: int,
        limit: int,
        *,
        area_ids: Collection[int] | None = None,
        camera_id: int | None = None,
        starred: bool | None = None,
        has_clip: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ):
        """Newest first (uses ix_events_area_detected when filtering by area)."""
        stmt = _filter_areas(select(Event), area_ids)
        if camera_id is not None:
            stmt = stmt.where(Event.camera_id == camera_id)
        if starred is not None:
            stmt = stmt.where(Event.starred.is_(starred))
        if has_clip is not None:
            stmt = stmt.where(Event.clip_path.is_not(None) if has_clip else Event.clip_path.is_(None))
        if since is not None:
            stmt = stmt.where(Event.detected_at >= since)
        if until is not None:
            stmt = stmt.where(Event.detected_at < until)
        return paginate(self.session, stmt.order_by(Event.detected_at.desc(), Event.seq.desc()), page, limit)

    def list_since(self, seq: int, *, area_ids: Collection[int] | None = None, limit: int = 100) -> Sequence[Event]:
        """Events created or changed after `seq`, oldest first. For the SSE stream (Last-Event-ID)."""
        stmt = _filter_areas(select(Event).where(Event.seq > seq), area_ids)
        return self.session.scalars(stmt.order_by(Event.seq).limit(limit)).all()

    def set_starred(self, event: Event, starred: bool) -> None:
        event.starred = starred
        self.session.flush()  # Event.seq is bumped by the UPDATE, so SSE clients see the change

    def set_clip(self, event: Event, clip_path: str, size_bytes: int) -> None:
        event.clip_path = clip_path
        event.clip_size_bytes = size_bytes
        self.session.flush()

    def get_many(self, ids: Sequence[UUID]) -> list[Event]:
        return list(self.session.scalars(select(Event).where(Event.id.in_(ids))))
