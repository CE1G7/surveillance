from fastapi import APIRouter

from app.deps import AdminUser, AuditDep, EdgeDep, SessionDep
from app.schemas import AdminEdgeConfig, EdgeConfigPatch

router = APIRouter(prefix="/admin", tags=["admin"])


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
