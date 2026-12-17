import asyncio
import logging
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import func, or_, select, tuple_
from starlette.concurrency import run_in_threadpool

from app.db import SessionLocal
from app.models import Event
from app.repositories.audit import AuditLogRepository
from app.repositories.edge import EdgeRepository
from app.schemas import RetentionSettings
from app.storage import get_storage
from app.util import utcnow

logger = logging.getLogger(__name__)
BATCH_SIZE = 100
RETENTION_LOCK = 0x46523132  # FR12
Cursor = tuple[datetime, UUID]


def purge_batch(now: datetime, after: Cursor | None = None) -> Cursor | None:
    with SessionLocal.begin() as session:
        # Transaction-scoped so even an exception releases the lock before pooling.
        if not session.scalar(select(func.pg_try_advisory_xact_lock(RETENTION_LOCK))):
            return None
        config = EdgeRepository(session).get_config(lock="read")
        days = RetentionSettings.model_validate(config).retention_days
        query = select(Event).where(Event.detected_at <= now - timedelta(days=days))
        if after:
            query = query.where(tuple_(Event.detected_at, Event.id) > after)
        events = session.scalars(
            query.order_by(Event.detected_at, Event.id).limit(BATCH_SIZE).with_for_update(skip_locked=True)
        ).all()
        if not events:
            return None

        storage = get_storage()
        failed = 0
        for event in events:
            try:
                for key in {event.snapshot_path, event.clip_path} - {None}:
                    # Legacy events may share files. Autoflush excludes earlier deletions.
                    shared = select(Event.id).where(
                        Event.id != event.id, or_(Event.snapshot_path == key, Event.clip_path == key)
                    ).exists()
                    if not session.scalar(select(shared)):
                        storage.delete(key, raise_on_error=True)
            except (OSError, ValueError):
                logger.exception("Could not remove expired media; will retry next run")
                failed += 1
                continue
            session.delete(event)

        audit = AuditLogRepository(session)
        if len(events) > failed:
            audit.record("retention_cleanup", detail=f"Deleted {len(events) - failed} events; policy: {days} days")
        if failed:
            audit.record("retention_cleanup_failed", detail=f"Retrying {failed} events next run")
        # Advance past failed rows too, so one broken file cannot stall the sweep.
        if len(events) == BATCH_SIZE:
            return events[-1].detected_at, events[-1].id
        return None


async def run_retention(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            now = utcnow()
            cursor = None
            while not stop.is_set():
                cursor = await run_in_threadpool(purge_batch, now, cursor)
                if cursor is None:
                    break
        except Exception:
            logger.exception("Retention cleanup failed; retrying next hour")
        try:
            await asyncio.wait_for(stop.wait(), timeout=3600)
        except asyncio.TimeoutError:
            pass
