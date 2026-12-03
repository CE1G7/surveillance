from collections.abc import Collection

from sqlalchemy import select

from app.models import Area, User
from app.repositories.base import Repository, UnknownReference, paginate


class UserRepository(Repository[User]):
    model = User

    def get_by_email(self, email: str) -> User | None:
        # Emails are always stored lower-case.
        return self.session.scalar(select(User).where(User.email == email.lower()))

    def list_page(self, page: int, limit: int):
        return paginate(self.session, select(User).order_by(User.id), page, limit)

    def set_areas(self, user: User, area_ids: Collection[int]) -> None:
        """Replace the user's area assignments. Raises UnknownReference for ids that don't exist."""
        wanted = set(area_ids)
        areas = list(self.session.scalars(select(Area).where(Area.id.in_(wanted)))) if wanted else []
        missing = wanted - {a.id for a in areas}
        if missing:
            raise UnknownReference(f"Unknown area ids: {sorted(missing)}")
        user.areas = areas
        self.session.flush()
