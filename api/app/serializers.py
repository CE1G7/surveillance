from datetime import datetime, timezone

from app.config import get_settings
from app.models import Area, Camera, EdgeConfigRecord, EdgeHeartbeat, Event
from app.schemas import AreaCameraStatus, AreaStatus, BBox, CameraOut, EdgeCameraStatus, EdgeConfigStatus, EdgeStatus, EventOut, Zone
from app.security import create_media_token


def aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def camera_out(camera: Camera, *, include_rtsp: bool) -> CameraOut:
    return CameraOut(
        id=camera.id,
        name=camera.name,
        kind=camera.kind,
        area_id=camera.area_id,
        enabled=camera.enabled,
        stream_path=camera.stream_path,
        zones=[Zone.model_validate(zone) for zone in camera.zones],
        rtsp_url=camera.rtsp_url if include_rtsp else None,
        created_at=camera.created_at,
    )


def media_url(kind: str, resource_id, user_id: int) -> str:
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
            AreaCameraStatus(camera_id=c.id, name=c.name, streaming=streaming.get(c.id, False) if online else None)
            for c in cameras
        ],
    )


def edge_status(
    cameras: list[Camera], heartbeat: EdgeHeartbeat | None, now: datetime, *, config: EdgeConfigRecord | None = None,
) -> EdgeStatus:
    online, streaming = edge_state(heartbeat, now)
    status = EdgeStatus(
        online=online,
        last_heartbeat=heartbeat.received_at if heartbeat else None,
        uptime_seconds=heartbeat.uptime_seconds if online and heartbeat else None,
        cameras=[
            EdgeCameraStatus(
                camera_id=camera.id, area_id=camera.area_id, name=camera.name,
                streaming=streaming.get(camera.id, False) if online else None,
            )
            for camera in cameras
        ],
    )
    if config is not None:
        device_version = (heartbeat.config_version or None) if heartbeat else None
        if heartbeat and not online:
            sync = "offline"
        elif device_version is None or device_version > config.version:
            sync = "unknown"
        elif device_version == config.version:
            sync = "in_sync"
        else:
            sync = "pending"
        status.configuration = EdgeConfigStatus(
            server_version=config.version,
            device_version=device_version,
            updated_at=config.updated_at,
            sync_status=sync,
        )
    return status
