"""Building API response objects from ORM objects, where it takes more than copying attributes."""
from datetime import datetime, timezone

from app.config import get_settings
from app.models import Area, Camera, EdgeHeartbeat, Event
from app.schemas import AreaCameraStatus, AreaStatus, BBox, CameraOut, EventOut
from app.security import create_media_token


def aware(dt: datetime) -> datetime:
    """Treat a naive datetime (some drivers/test databases drop the time zone) as UTC."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def camera_out(camera: Camera, *, include_rtsp: bool) -> CameraOut:
    """rtsp_url can contain camera credentials, so only admins get it."""
    out = CameraOut.model_validate(camera)
    return out if include_rtsp else out.model_copy(update={"rtsp_url": None})


def media_url(kind: str, resource_id, user_id: int) -> str:
    """Signed, short-lived URL for a clip or snapshot, usable directly in a <video>/<img> tag."""
    token = create_media_token(kind, str(resource_id), user_id)
    return f"{get_settings().api_prefix}/media/{kind}s/{resource_id}?token={token}"


def event_out(event: Event, user_id: int) -> EventOut:
    return EventOut(
        id=event.id,
        seq=event.seq,
        camera_id=event.camera_id,
        area_id=event.area_id,
        detected_at=event.detected_at,
        received_at=event.received_at,
        confidence=event.confidence,
        bbox=BBox(**event.bbox) if event.bbox else None,
        zone_id=event.zone_id,
        config_version=event.config_version,
        starred=event.starred,
        has_clip=event.clip_path is not None,
        snapshot_url=media_url("snapshot", event.id, user_id) if event.snapshot_path else None,
        clip_url=media_url("clip", event.id, user_id) if event.clip_path else None,
    )


def edge_state(heartbeat: EdgeHeartbeat | None, now: datetime) -> tuple[bool, dict[int, bool]]:
    """(is the edge device online, {camera_id: streaming}) from the latest heartbeat.
    Offline = no heartbeat yet, or none for EDGE_OFFLINE_AFTER_SECONDS."""
    if heartbeat is None:
        return False, {}
    age = (now - aware(heartbeat.received_at)).total_seconds()
    if age > get_settings().edge_offline_after_seconds:
        return False, {}
    return True, {c["camera_id"]: bool(c.get("streaming")) for c in (heartbeat.cameras or [])}


def area_status(area: Area, cameras: list[Camera], heartbeat: EdgeHeartbeat | None, now: datetime) -> AreaStatus:
    online, streaming = edge_state(heartbeat, now)
    return AreaStatus(
        area_id=area.id,
        edge_online=online,
        last_heartbeat=heartbeat.received_at if heartbeat else None,
        cameras=[
            # None = unknown because the edge device is offline; a camera it doesn't report counts as not streaming
            AreaCameraStatus(camera_id=c.id, name=c.name, streaming=streaming.get(c.id, False) if online else None)
            for c in cameras
        ],
    )
