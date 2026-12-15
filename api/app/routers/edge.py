from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.deps import CamerasDep, EdgeDep, EventsDep, SessionDep, StorageDep, require_edge
from app.event_media import attach_clip, event_exists, ingest_event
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

router = APIRouter(prefix="/edge", tags=["edge"], dependencies=[Depends(require_edge)])


@router.get("/config", response_model=EdgeConfig)
def get_config(request: Request, response: Response, edge: EdgeDep, cameras: CamerasDep):
    config = edge.get_config(shared_lock=True)
    etag = f'"{config.version}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    response.headers["ETag"] = etag
    return EdgeConfig(
        version=config.version,
        cameras=[EdgeCameraConfig.model_validate(c, from_attributes=True) for c in cameras.list_all(include_rtsp=True)],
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
    event, created = ingest_event(event_id, body, session, events, cameras, storage)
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
async def upload_clip(event_id: UUID, request: Request, storage: StorageDep):
    max_bytes = get_settings().max_clip_bytes
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "video/mp4":
        raise HTTPException(415, "Content-Type must be video/mp4")
    try:
        length = int(request.headers.get("content-length", "0"))
        if length < 0:
            raise ValueError
    except ValueError:
        raise HTTPException(400, "Invalid Content-Length") from None
    if length > max_bytes:
        raise HTTPException(413, "Clip too large")
    if not await run_in_threadpool(event_exists, event_id):
        raise HTTPException(404, "Event not found")
    try:
        key, size = await storage.save_clip(event_id, request.stream(), max_bytes)
    except ClipTooLarge:
        raise HTTPException(413, "Clip too large") from None

    await run_in_threadpool(attach_clip, event_id, key, size, storage)
    return ClipAck(id=event_id, size_bytes=size)
