import uuid

from fastapi import APIRouter, HTTPException

from app.util import conflict_on_integrity, scope_area_ids
from app.deps import AdminUser, AreasDep, AuditDep, CamerasDep, CurrentUser, EdgeDep, SessionDep, ensure_area_access
from app.enums import Role
from app.models import Camera
from app.schemas import CameraIn, CameraOut, Zone
from app.serializers import camera_out

router = APIRouter(prefix="/cameras", tags=["cameras"])


def _zones_json(zones: list[Zone]) -> list[dict]:
    ids = {zone.id for zone in zones if zone.id is not None}
    out = []
    for zone in zones:
        data = zone.model_dump(mode="json")
        if data["id"] is None:
            zone_id = uuid.uuid4().hex
            while zone_id in ids:
                zone_id = uuid.uuid4().hex
            data["id"] = zone_id
            ids.add(zone_id)
        out.append(data)
    return out


def _require_area(areas: AreasDep, area_id: int) -> None:
    if areas.get(area_id) is None:
        raise HTTPException(422, f"Unknown area_id {area_id}")


def _get_visible_camera(camera_id: int, user, cameras: CamerasDep) -> Camera:
    camera = cameras.get(camera_id)
    if camera is None:
        raise HTTPException(404, "Camera not found")
    ensure_area_access(user, camera.area_id)
    return camera


@router.get("", response_model=list[CameraOut])
def list_cameras(user: CurrentUser, areas: AreasDep, cameras: CamerasDep, area_id: int | None = None):
    area_ids = scope_area_ids(areas.accessible_ids(user), area_id)
    is_admin = user.role == Role.admin
    return [camera_out(c, include_rtsp=is_admin) for c in cameras.list_all(area_ids, include_rtsp=is_admin)]


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(camera_id: int, user: CurrentUser, cameras: CamerasDep):
    camera = _get_visible_camera(camera_id, user, cameras)
    return camera_out(camera, include_rtsp=user.role == Role.admin)


@router.post("", response_model=CameraOut, status_code=201)
def create_camera(
    body: CameraIn, admin: AdminUser, session: SessionDep, areas: AreasDep, cameras: CamerasDep, edge: EdgeDep, audit: AuditDep
):
    _require_area(areas, body.area_id)
    with conflict_on_integrity(session, "The selected area no longer exists", "cameras_area_id_fkey"):
        camera = cameras.add(
            Camera(
                name=body.name, kind=body.kind, area_id=body.area_id, rtsp_url=body.rtsp_url, enabled=body.enabled,
                zones=_zones_json(body.zones),
                stream_path=f"pending-{uuid.uuid4().hex}",  # replaced below, once the id is known
            )
        )
        camera.stream_path = f"camera-{camera.id}"
        edge.bump_config_version()
        audit.record("camera_created", user_id=admin.id, area_id=camera.area_id, detail=f"camera {camera.id}")
        session.commit()
    return camera_out(camera, include_rtsp=True)


@router.put("/{camera_id}", response_model=CameraOut)
def update_camera(
    camera_id: int, body: CameraIn, admin: AdminUser, session: SessionDep, areas: AreasDep, cameras: CamerasDep, edge: EdgeDep, audit: AuditDep
):
    camera = cameras.get(camera_id)
    if camera is None:
        raise HTTPException(404, "Camera not found")
    _require_area(areas, body.area_id)
    with conflict_on_integrity(session, "The selected area no longer exists", "cameras_area_id_fkey"):
        camera.name, camera.kind, camera.area_id = body.name, body.kind, body.area_id
        camera.rtsp_url, camera.enabled, camera.zones = body.rtsp_url, body.enabled, _zones_json(body.zones)
        edge.bump_config_version()
        audit.record("camera_updated", user_id=admin.id, area_id=camera.area_id, detail=f"camera {camera.id}")
        session.commit()
    return camera_out(camera, include_rtsp=True)


@router.delete("/{camera_id}", status_code=204)
def delete_camera(camera_id: int, admin: AdminUser, session: SessionDep, cameras: CamerasDep, edge: EdgeDep, audit: AuditDep):
    camera = cameras.get(camera_id)
    if camera is None:
        raise HTTPException(404, "Camera not found")
    area_id = camera.area_id
    with conflict_on_integrity(
        session, "Camera has recorded events and cannot be deleted; disable it instead", "events_camera_id_fkey"
    ):
        cameras.delete(camera)
        edge.bump_config_version()
        audit.record("camera_deleted", user_id=admin.id, area_id=area_id, detail=f"camera {camera_id}")
        session.commit()
    return None
