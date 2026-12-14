from collections.abc import Collection

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.enums import Role
from app.models import Area, User
from app.repositories.base import Repository, UnknownReference


class UserRepository(Repository[User]):
    model = User

    def get_by_email(self, email: str) -> User | None:
        return self.session.scalar(select(User).where(User.email == email.lower()))

    def get_for_update(self, user_id: int) -> User | None:
        return self.session.get(User, user_id, with_for_update=True)

    def list_all(self, *, area_id: int | None = None, role: Role | None = None) -> list[User]:
        stmt = select(User).options(selectinload(User.areas).load_only(Area.id)).order_by(User.id)
        if area_id is not None:
            stmt = stmt.where(User.areas.any(Area.id == area_id))
        if role is not None:
            stmt = stmt.where(User.role == role)
        return list(self.session.scalars(stmt))

    def set_areas(self, user: User, area_ids: Collection[int]) -> None:
        wanted = set(area_ids)
        areas = list(self.session.scalars(select(Area).where(Area.id.in_(wanted)))) if wanted else []
        missing = wanted - {a.id for a in areas}
        if missing:
            raise UnknownReference(f"Unknown area ids: {sorted(missing)}")
        user.areas = areas
        self.session.flush()
