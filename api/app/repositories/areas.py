from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.enums import Role
from app.models import Area, Camera, User, user_areas
from app.repositories.base import Repository


class AreaRepository(Repository[Area]):
    model = Area

    def get_by_name(self, name: str) -> Area | None:
        return self.session.scalar(select(Area).where(Area.name == name))

    def list_all(self) -> list[Area]:
        stmt = select(Area).options(selectinload(Area.cameras).load_only(Camera.id)).order_by(Area.id)
        return list(self.session.scalars(stmt))

    def list_for_user(self, user: User) -> list[Area]:
        if user.role == Role.admin:
            return self.list_all()
        stmt = (
            select(Area)
            .join(user_areas, user_areas.c.area_id == Area.id)
            .where(user_areas.c.user_id == user.id)
            .options(selectinload(Area.cameras).load_only(Camera.id))
            .order_by(Area.id)
        )
        return list(self.session.scalars(stmt))

    def accessible_ids(self, user: User) -> list[int] | None:
        if user.role == Role.admin:
            return None
        stmt = select(user_areas.c.area_id).where(user_areas.c.user_id == user.id)
        return list(self.session.scalars(stmt))
