import base64
import binascii
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.deps import CamerasDep, EdgeDep, EventsDep, SessionDep, StorageDep, require_edge
from app.schemas import (
    ClipAck,
    DetectionSettings,
    EdgeCameraConfig,
    EdgeConfig,
    EdgeEventAck,
    EdgeEventCreate,
    HeartbeatIn,
    HeartbeatOut,
)
from app.storage import ClipTooLarge
from app.util import utcnow

# Every endpoint here is for the edge device and needs its X-Edge-Key header.
router = APIRouter(prefix="/edge", tags=["edge"], dependencies=[Depends(require_edge)])


@router.get("/config", response_model=EdgeConfig)
def get_config(request: Request, response: Response, session: SessionDep, edge: EdgeDep, cameras: CamerasDep):
    config = edge.get_config()
    session.commit()  # the row is created on first use
    etag = f'"{config.version}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    response.headers["ETag"] = etag
    return EdgeConfig(
        version=config.version,
        cameras=[EdgeCameraConfig.model_validate(c, from_attributes=True) for c in cameras.list_all()],
        detection=DetectionSettings(**config.detection),
        retention_days=config.retention_days,
    )


@router.post("/heartbeat", response_model=HeartbeatOut)
def heartbeat(body: HeartbeatIn, session: SessionDep, edge: EdgeDep):
    edge.record_heartbeat(body.config_version, body.uptime_seconds, [c.model_dump() for c in body.cameras])
    latest = edge.get_config().version
    session.commit()
    return HeartbeatOut(
        server_time=utcnow(),
        latest_config_version=latest,
        config_changed=body.config_version != latest,  # None (never fetched a config) counts as changed
    )


@router.post("/events/{event_id}", response_model=EdgeEventAck, status_code=201)
def create_event(
    event_id: UUID, body: EdgeEventCreate, request: Request, response: Response,
    session: SessionDep, events: EventsDep, cameras: CamerasDep, storage: StorageDep,
):
    """201 on first receipt; 200 with created=false when the edge device retries an event we already have
    (the id comes from the edge device, which makes retries after an outage safe)."""
    event = events.get(event_id)
    created = False
    if event is None:
        camera = cameras.get(body.camera_id)
        if camera is None:
            raise HTTPException(422, f"Unknown camera_id {body.camera_id}")
        snapshot_key = None
        if body.snapshot_base64:
            try:
                data = base64.b64decode(body.snapshot_base64, validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(422, "snapshot_base64 is not valid base64") from None
            if len(data) > get_settings().max_snapshot_bytes:
                raise HTTPException(413, "Snapshot too large")
            snapshot_key = storage.save_snapshot(event_id, data)
        created = events.add_if_new(
            {
                "id": event_id,
                "camera_id": camera.id,
                "area_id": camera.area_id,  # copied now, so the event stays in this area even if the camera moves
                "detected_at": body.detected_at,
                "confidence": body.confidence,
                "bbox": body.bbox.model_dump() if body.bbox else None,
                "zone_id": body.zone_id,
                "config_version": body.config_version,
                "snapshot_path": snapshot_key,
            }
        )
        session.commit()
        event = events.get(event_id)  # on a lost race, the event the other request created
    response.status_code = 201 if created else 200
    return EdgeEventAck(
        id=event_id,
        created=created,
        has_snapshot=event.snapshot_path is not None,
        has_clip=event.clip_path is not None,
        clip_upload_url=str(request.app.url_path_for("upload_clip", event_id=event_id)),
    )


@router.put(
    "/events/{event_id}/clip",
    response_model=ClipAck,
    openapi_extra={"requestBody": {"required": True, "content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}}}},
)
async def upload_clip(event_id: UUID, request: Request, session: SessionDep, events: EventsDep, storage: StorageDep):
    """Raw video bytes in the body (Content-Type: video/mp4). Streamed to disk, never held in memory.
    Uploading again replaces the clip."""
    max_bytes = get_settings().max_clip_bytes
    if not request.headers.get("content-type", "").startswith("video/mp4"):
        raise HTTPException(415, "Content-Type must be video/mp4")
    if int(request.headers.get("content-length") or 0) > max_bytes:
        raise HTTPException(413, "Clip too large")
    event = await run_in_threadpool(events.get, event_id)
    if event is None:
        raise HTTPException(404, "Event not found")
    try:
        key, size = await storage.save_clip(event_id, request.stream(), max_bytes)
    except ClipTooLarge:
        raise HTTPException(413, "Clip too large") from None

    def save() -> None:
        events.set_clip(event, key, size)  # also bumps seq, so dashboards are told the clip is ready
        session.commit()

    await run_in_threadpool(save)
    return ClipAck(id=event_id, size_bytes=size)
