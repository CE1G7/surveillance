import base64
import binascii
import logging
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import SessionLocal
from app.models import Event
from app.repositories import CameraRepository, EventRepository
from app.schemas import EdgeEventCreate
from app.storage import LocalStorage

logger = logging.getLogger(__name__)


def discard_failed_write(storage: LocalStorage, key: str, error: Exception) -> None:
    if isinstance(error, DBAPIError) and error.connection_invalidated:
        # A disconnect during commit leaves its outcome unknown. Keep the file
        # rather than risk breaking an event that was committed successfully.
        logger.warning("Keeping media file %s because the database write outcome is unknown", key)
        return
    storage.delete(key)


def ingest_event(
    event_id: UUID, body: EdgeEventCreate, session: Session,
    events: EventRepository, cameras: CameraRepository, storage: LocalStorage,
) -> tuple[Event, bool]:
    existing = events.get(event_id)
    if existing is not None:
        return existing, False
    camera = cameras.get(body.camera_id)
    if camera is None:
        raise HTTPException(422, f"Unknown camera_id {body.camera_id}")

    snapshot_key = None
    if body.snapshot_base64:
        max_bytes = get_settings().max_snapshot_bytes
        if len(body.snapshot_base64) > 4 * ((max_bytes + 2) // 3):
            raise HTTPException(413, "Snapshot too large")
        try:
            data = base64.b64decode(body.snapshot_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "snapshot_base64 is not valid base64") from None
        if len(data) > max_bytes:
            raise HTTPException(413, "Snapshot too large")
        snapshot_key = storage.save_snapshot(event_id, data)
    try:
        created = events.add_if_new({
            "id": event_id,
            "camera_id": camera.id,
            "area_id": camera.area_id,
            "detected_at": body.detected_at,
            "confidence": body.confidence,
            "bbox": body.bbox.model_dump() if body.bbox is not None else None,
            "zone_id": body.zone_id,
            "config_version": body.config_version,
            "snapshot_path": snapshot_key,
        })
        session.commit()
    except Exception as error:
        session.rollback()
        if snapshot_key is not None:
            discard_failed_write(storage, snapshot_key, error)
        raise
    if not created and snapshot_key is not None:
        storage.delete(snapshot_key)
    event = events.get(event_id)
    if event is None:
        raise HTTPException(404, "Event not found")
    return event, created


def event_exists(event_id: UUID) -> bool:
    with SessionLocal() as session:
        return EventRepository(session).get(event_id) is not None


def attach_clip(event_id: UUID, key: str, size: int, storage: LocalStorage) -> None:
    # Keep a session off the event loop, and out of the upload itself. Lock the
    # event while replacing its clip so concurrent uploads cannot delete the winner.
    try:
        with SessionLocal.begin() as session:
            events = EventRepository(session)
            event = events.get_for_update(event_id)
            if event is None:
                raise HTTPException(404, "Event not found")
            previous = event.clip_path
            events.set_clip(event, key, size)
    except Exception as error:
        discard_failed_write(storage, key, error)
        raise
    # Seeded and legacy paths may be shared. Only clean up files owned by this event.
    if previous is not None and previous.startswith(f"clips/{event_id}-"):
        storage.delete(previous)
