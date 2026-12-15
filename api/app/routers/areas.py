from fastapi import APIRouter, HTTPException

from app.util import conflict_on_integrity, page_of
from app.deps import (
    AdminUser,
    AreasDep,
    AuditDep,
    CamerasDep,
    CurrentUser,
    EdgeDep,
    LimitQ,
    PageQ,
    SessionDep,
    ensure_area_access,
)
from app.models import Area
from app.schemas import AreaIn, AreaOut, AreaStatus, AuditLogOut, Page
from app.serializers import area_status
from app.util import utcnow

router = APIRouter(prefix="/areas", tags=["areas"])

NAME_TAKEN = "An area with that name already exists"


def _get_visible_area(area_id: int, user, areas: AreasDep) -> Area:
    ensure_area_access(user, area_id)
    area = areas.get(area_id)
    if area is None:
        raise HTTPException(404, "Area not found")
    return area


@router.get("", response_model=list[AreaOut])
def list_areas(user: CurrentUser, areas: AreasDep):
    return areas.list_for_user(user)


@router.get("/{area_id}/status", response_model=AreaStatus)
def get_area_status(area_id: int, user: CurrentUser, areas: AreasDep, cameras: CamerasDep, edge: EdgeDep):
    area = _get_visible_area(area_id, user, areas)
    return area_status(area, cameras.list_all([area.id]), edge.get_heartbeat(), utcnow())


@router.post("", response_model=AreaOut, status_code=201)
def create_area(body: AreaIn, admin: AdminUser, session: SessionDep, areas: AreasDep, audit: AuditDep):
    if areas.get_by_name(body.name):
        raise HTTPException(409, NAME_TAKEN)
    with conflict_on_integrity(session, NAME_TAKEN, "areas_name_key"):
        area = areas.add(Area(name=body.name, description=body.description))
        audit.record("area_created", user_id=admin.id, area_id=area.id)
        session.commit()
    return area


@router.put("/{area_id}", response_model=AreaOut)
def update_area(area_id: int, body: AreaIn, admin: AdminUser, session: SessionDep, areas: AreasDep, audit: AuditDep):
    area = areas.get(area_id)
    if area is None:
        raise HTTPException(404, "Area not found")
    other = areas.get_by_name(body.name)
    if other is not None and other.id != area.id:
        raise HTTPException(409, NAME_TAKEN)
    with conflict_on_integrity(session, NAME_TAKEN, "areas_name_key"):
        area.name, area.description = body.name, body.description
        audit.record("area_updated", user_id=admin.id, area_id=area.id)
        session.commit()
    return area


@router.delete("/{area_id}", status_code=204)
def delete_area(area_id: int, admin: AdminUser, session: SessionDep, areas: AreasDep, audit: AuditDep):
    area = areas.get(area_id)
    if area is None:
        raise HTTPException(404, "Area not found")
    if area.cameras:
        raise HTTPException(409, "Area still has cameras; move or delete them first")
    # Events keep their area for as long as they exist, so an area with recorded events can't be deleted.
    with (
        conflict_on_integrity(session, "Area still has recorded events and cannot be deleted", "events_area_id_fkey"),
        conflict_on_integrity(session, "Area still has cameras; move or delete them first", "cameras_area_id_fkey"),
    ):
        areas.delete(area)
        audit.record("area_deleted", user_id=admin.id, detail=f"area {area_id}")
        session.commit()
    return None


@router.get("/{area_id}/logs", response_model=Page[AuditLogOut])
def area_logs(area_id: int, _: AdminUser, areas: AreasDep, audit: AuditDep, page: PageQ = 1, limit: LimitQ = 50):
    if areas.get(area_id) is None:
        raise HTTPException(404, "Area not found")
    items, total = audit.list_page(page, limit, area_ids=[area_id])
    return page_of(AuditLogOut, items, total, page, limit)
