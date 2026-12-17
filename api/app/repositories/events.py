from collections.abc import Collection, Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on, insert as pg_insert

from app.models import Event
from app.repositories.base import Repository, paginate


def _filter_areas(stmt, area_ids: Collection[int] | None):
    # None = no restriction (admin)
    return stmt if area_ids is None else stmt.where(Event.area_id.in_(area_ids))


class EventRepository(Repository[Event]):
    model = Event

    def _lock_event_changes(self) -> None:
        # SSE advances by sequence number, so event changes must commit in the
        # same order their numbers are allocated.
        if self.session.get_bind().dialect.name == "postgresql":
            self.session.execute(select(func.pg_advisory_xact_lock(1937075308, 2)))

    def add(self, obj: Event) -> Event:
        self._lock_event_changes()
        return super().add(obj)

    def add_if_new(self, values: dict) -> bool:
        self._lock_event_changes()
        stmt = pg_insert(Event).values(**values).on_conflict_do_nothing(index_elements=["id"]).returning(Event.id)
        return self.session.execute(stmt).scalar_one_or_none() is not None

    def list_page(
        self,
        page: int,
        limit: int,
        *,
        area_ids: Collection[int] | None = None,
        camera_id: int | None = None,
        min_confidence: float | None = None,
        starred: bool | None = None,
        has_clip: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ):
        stmt = _filter_areas(select(Event), area_ids)
        if camera_id is not None:
            stmt = stmt.where(Event.camera_id == camera_id)
        if min_confidence is not None:
            stmt = stmt.where(Event.confidence >= min_confidence)
        if starred is not None:
            stmt = stmt.where(Event.starred.is_(starred))
        if has_clip is not None:
            stmt = stmt.where(Event.clip_path.is_not(None) if has_clip else Event.clip_path.is_(None))
        if since is not None:
            stmt = stmt.where(Event.detected_at >= since)
        if until is not None:
            stmt = stmt.where(Event.detected_at < until)
        return paginate(self.session, stmt.order_by(Event.detected_at.desc(), Event.seq.desc()), page, limit)

    def latest_per_camera(self, area_ids: Collection[int] | None) -> Sequence[Event]:
        stmt = _filter_areas(select(Event), area_ids).ext(distinct_on(Event.camera_id))
        return self.session.scalars(stmt.order_by(Event.camera_id, Event.detected_at.desc(), Event.seq.desc())).all()

    def list_since(self, seq: int, *, area_ids: Collection[int] | None = None, limit: int = 100) -> Sequence[Event]:
        # Events created or changed after `seq`, oldest first. For the SSE stream (Last-Event-ID).
        stmt = _filter_areas(select(Event).where(Event.seq > seq), area_ids)
        return self.session.scalars(stmt.order_by(Event.seq).limit(limit)).all()

    def latest_seq(self) -> int:
        return self.session.scalar(select(func.max(Event.seq))) or 0

    def get_for_update(self, event_id: UUID) -> Event | None:
        self._lock_event_changes()
        return self.session.get(Event, event_id, with_for_update=True, populate_existing=True)

    def set_starred(self, event: Event, starred: bool) -> None:
        self._lock_event_changes()
        event.starred = starred
        self.session.flush()
        # Callers may have read the event before a concurrent clip upload.
        # Return the new sequence and the clip from the same revision.
        self.session.refresh(event)

    def set_clip(self, event: Event, clip_path: str, size_bytes: int) -> None:
        self._lock_event_changes()
        event.clip_path = clip_path
        event.clip_size_bytes = size_bytes
        self.session.flush()
