from datetime import timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.config import get_settings
from app.deps import (
    AuditDep,
    CamerasDep,
    CurrentUser,
    EdgeDep,
    EventsDep,
    SessionDep,
    StorageDep,
    UsersDep,
    ensure_area_access,
)
from app.models import Event
from app.schemas import StreamAccess, StreamEndpoint
from app.security import TokenError, create_stream_token, decode_media_token
from app.serializers import edge_state
from app.util import utcnow

router = APIRouter(prefix="/media", tags=["media"])


def _endpoint(base_url: str, path: str, token: str, expires_at, ready: bool) -> StreamEndpoint:
    return StreamEndpoint(
        whep_url=f"{base_url}/{path}/whep",
        hls_url=f"{base_url}/{path}/index.m3u8",
        token=token,
        expires_at=expires_at,
        ready=ready,
    )


@router.get("/streams/{stream_id}", response_model=StreamAccess)
def get_stream(
    stream_id: int, user: CurrentUser, session: SessionDep, cameras: CamerasDep, edge: EdgeDep, audit: AuditDep
):
    camera = cameras.get(stream_id) # stream_id = camera id
    if camera is None or not camera.enabled:
        raise HTTPException(404, "Camera not found")
    ensure_area_access(user, camera.area_id)
    settings = get_settings()
    token, expires_at = create_stream_token(camera.stream_path, user.id)
    online, streaming = edge_state(edge.get_heartbeat(), utcnow())
    ready = online and streaming.get(camera.id, False)
    audit.record("stream_access", user_id=user.id, area_id=camera.area_id, detail=f"camera {camera.id}")
    session.commit()
    return StreamAccess(
        stream_id=camera.id,
        camera_name=camera.name,
        kind=camera.kind,
        local=_endpoint(settings.edge_media_url, camera.stream_path, token, expires_at, ready),
        remote=_endpoint(settings.cloud_media_url, camera.stream_path, token, expires_at, ready),
    )


def _authorize_media(kind: str, event_id: UUID, token: str | None, users: UsersDep, events: EventsDep) -> tuple[Event, int]:
    if not token:
        raise HTTPException(401, "Missing token")
    try:
        user_id = decode_media_token(token, kind, str(event_id))
    except TokenError:
        raise HTTPException(401, "Invalid or expired link") from None
    user = users.get(user_id)
    event = events.get(event_id)
    if user is None or event is None:
        raise HTTPException(404, "Not found")
    ensure_area_access(user, event.area_id)
    return event, user_id


@router.get("/clips/{clip_id}", response_class=FileResponse)
def get_clip(
    clip_id: UUID, request: Request, session: SessionDep, users: UsersDep, events: EventsDep, audit: AuditDep,
    storage: StorageDep, token: Annotated[str | None, Query()] = None, download: bool = False,
):
    event, user_id = _authorize_media("clip", clip_id, token, users, events)
    path = storage.path(event.clip_path) if event.clip_path else None
    if path is None or not path.is_file():
        raise HTTPException(404, "Clip not found")
    filename = None
    if download:
        detected = event.detected_at.astimezone(timezone.utc)
        filename = f"camera-{event.camera_id}_{detected:%Y-%m-%d_%H-%M-%S}.mp4"
    # Skip subsequent range requests for playback and resumed downloads.
    range_header = request.headers.get("range")
    if range_header is None or range_header.startswith("bytes=0-"):
        audit.record(
            "clip_downloaded" if download else "clip_viewed",
            user_id=user_id,
            area_id=event.area_id,
            detail=f"event {clip_id}, camera {event.camera_id}" if download else f"event {clip_id}",
        )
        session.commit()
    return FileResponse(path, media_type="video/mp4", filename=filename)


@router.get("/snapshots/{snapshot_id}", response_class=FileResponse)
def get_snapshot(
    snapshot_id: UUID, users: UsersDep, events: EventsDep, storage: StorageDep, token: Annotated[str | None, Query()] = None,
):
    event, _ = _authorize_media("snapshot", snapshot_id, token, users, events)
    path = storage.path(event.snapshot_path) if event.snapshot_path else None
    if path is None or not path.is_file():
        raise HTTPException(404, "Snapshot not found")
    return FileResponse(path, media_type="image/jpeg")
