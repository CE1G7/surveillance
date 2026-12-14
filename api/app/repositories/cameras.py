from collections.abc import Collection

from sqlalchemy import select
from sqlalchemy.orm import undefer

from app.models import Camera
from app.repositories.base import Repository


class CameraRepository(Repository[Camera]):
    model = Camera

    def list_all(self, area_ids: Collection[int] | None = None, *, include_rtsp: bool = False) -> list[Camera]:
        stmt = select(Camera).order_by(Camera.id)
        if area_ids is not None:
            stmt = stmt.where(Camera.area_id.in_(area_ids))
        if include_rtsp:
            stmt = stmt.options(undefer(Camera.rtsp_url))
        return list(self.session.scalars(stmt))
