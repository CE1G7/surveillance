from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query

from app.deps import AdminUser, AuditDep, EdgeDep, LimitQ, PageQ, SessionDep
from app.schemas import AdminEdgeConfig, AuditLogOut, EdgeConfigPatch, Page, RetentionSettings
from app.util import page_of

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/audit-logs/actions")
def audit_actions(_: AdminUser, audit: AuditDep) -> list[str]:
    return audit.list_actions()


@router.get("/audit-logs", response_model=Page[AuditLogOut])
def audit_logs(
    _: AdminUser,
    audit: AuditDep,
    action: str | None = None,
    user_id: int | None = None,
    area_id: int | None = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: datetime | None = None,
    page: PageQ = 1,
    limit: LimitQ = 50,
):
    items, total = audit.list_page(
        page, limit, area_ids=[area_id] if area_id is not None else None,
        user_id=user_id, action=action, since=from_, until=to,
    )
    return page_of(AuditLogOut, items, total, page, limit)


@router.get("/retention", response_model=RetentionSettings)
def get_retention(_: AdminUser, edge: EdgeDep):
    return edge.get_config()


@router.patch("/retention", response_model=RetentionSettings)
def update_retention(body: RetentionSettings, admin: AdminUser, edge: EdgeDep, audit: AuditDep, session: SessionDep):
    config = edge.get_config(lock="write")
    previous = config.retention_days
    if previous != body.retention_days:
        config.retention_days = body.retention_days
        config.version += 1
        audit.record("retention_updated", user_id=admin.id, detail=f"{previous} to {config.retention_days} days")
    session.commit()
    return config


@router.get("/edge-config", response_model=AdminEdgeConfig)
def get_edge_config(_: AdminUser, edge: EdgeDep):
    return edge.get_config()


@router.patch("/edge-config", response_model=AdminEdgeConfig)
def update_edge_config(body: EdgeConfigPatch, admin: AdminUser, edge: EdgeDep, audit: AuditDep, session: SessionDep):
    config, changed = edge.update_detection(body.detection)
    if changed:
        audit.record("edge_config_updated", user_id=admin.id, detail=f"version {config.version}: {', '.join(changed)}")
    session.commit()
    return config
