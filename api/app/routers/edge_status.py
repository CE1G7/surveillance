from fastapi import APIRouter

from app.deps import AreasDep, CamerasDep, CurrentUser, EdgeDep
from app.enums import Role
from app.schemas import EdgeStatus
from app.serializers import edge_status
from app.util import utcnow

router = APIRouter(tags=["edge status"])


@router.get("/edge-status", response_model=EdgeStatus, response_model_exclude_unset=True)
def get_edge_status(user: CurrentUser, areas: AreasDep, cameras: CamerasDep, edge: EdgeDep):
    return edge_status(
        cameras.list_all(areas.accessible_ids(user)),
        edge.get_heartbeat(),
        utcnow(),
        config=edge.get_config() if user.role == Role.admin else None,
    )
