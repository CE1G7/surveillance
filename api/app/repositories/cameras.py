from collections.abc import Collection

from sqlalchemy import select

from app.models import Camera
from app.repositories.base import Repository


class CameraRepository(Repository[Camera]):
    model = Camera

    def list_all(self, area_ids: Collection[int] | None = None) -> list[Camera]:
        """All cameras, optionally limited to some areas (None = no filter, empty = nothing)."""
        stmt = select(Camera).order_by(Camera.id)
        if area_ids is not None:
            stmt = stmt.where(Camera.area_id.in_(area_ids))
        return list(self.session.scalars(stmt))

    def list_enabled(self) -> list[Camera]:
        """Cameras the edge device should process (used to build its config)."""
        return list(self.session.scalars(select(Camera).where(Camera.enabled.is_(True)).order_by(Camera.id)))

    def get_by_stream_path(self, stream_path: str) -> Camera | None:
        return self.session.scalar(select(Camera).where(Camera.stream_path == stream_path))
