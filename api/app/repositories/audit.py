from collections.abc import Collection

from sqlalchemy import select

from app.models import AuditLog
from app.repositories.base import Repository, paginate


class AuditLogRepository(Repository[AuditLog]):
    model = AuditLog

    def record(
        self, action: str, *, user_id: int | None = None, area_id: int | None = None, detail: str | None = None
    ) -> AuditLog:
        return self.add(AuditLog(action=action, user_id=user_id, area_id=area_id, detail=detail))

    def list_page(
        self,
        page: int,
        limit: int,
        *,
        area_ids: Collection[int] | None = None,
        user_id: int | None = None,
        action: str | None = None,
    ):
        """Newest first. area_ids=None means no area filter (admin)."""
        stmt = select(AuditLog)
        if area_ids is not None:
            stmt = stmt.where(AuditLog.area_id.in_(area_ids))
        if user_id is not None:
            stmt = stmt.where(AuditLog.user_id == user_id)
        if action is not None:
            stmt = stmt.where(AuditLog.action == action)
        return paginate(self.session, stmt.order_by(AuditLog.timestamp.desc(), AuditLog.id.desc()), page, limit)
