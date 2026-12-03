from datetime import datetime

from sqlalchemy import delete, update

from app.models import RefreshToken
from app.repositories.base import Repository


class RefreshTokenRepository(Repository[RefreshToken]):
    model = RefreshToken  # primary key is the token id, `jti`

    def issue(self, jti: str, user_id: int, expires_at: datetime) -> RefreshToken:
        return self.add(RefreshToken(jti=jti, user_id=user_id, expires_at=expires_at))

    def revoke(self, jti: str) -> bool:
        """Mark one token revoked (logout). Returns False if it doesn't exist."""
        token = self.get(jti)
        if token is None:
            return False
        token.revoked = True
        self.session.flush()
        return True

    def revoke_all_for_user(self, user_id: int) -> int:
        """Revoke every active token of a user (password change/reset). Returns how many were revoked."""
        result = self.session.execute(
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked.is_(False))
            .values(revoked=True)
        )
        return result.rowcount

    def delete_expired(self, now: datetime) -> int:
        """Housekeeping: remove tokens that expired before `now`."""
        return self.session.execute(delete(RefreshToken).where(RefreshToken.expires_at < now)).rowcount
