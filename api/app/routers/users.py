from fastapi import APIRouter, HTTPException

from app.util import conflict_on_integrity
from app.deps import AdminUser, AuditDep, CurrentUser, SessionDep, TokensDep, UsersDep
from app.enums import Role
from app.models import User
from app.repositories import UnknownReference
from app.schemas import PasswordChange, UserCreate, UserOut, UserUpdate
from app.security import hash_password, verify_password

router = APIRouter(prefix="/users", tags=["users"])

EMAIL_TAKEN = "Email already in use"


def _set_areas(users: UsersDep, user: User, area_ids: list[int]) -> None:
    try:
        users.set_areas(user, area_ids)
    except UnknownReference as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/me", response_model=UserOut)
def read_me(user: CurrentUser):
    return user


@router.patch("/me/password", status_code=204)
def change_my_password(body: PasswordChange, user: CurrentUser, session: SessionDep, tokens: TokensDep, audit: AuditDep):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    tokens.revoke_all_for_user(user.id)  # signs the user out everywhere; access tokens expire on their own
    audit.record("password_changed", user_id=user.id)
    session.commit()
    return None


@router.get("", response_model=list[UserOut])
def list_users(_: AdminUser, users: UsersDep, area_id: int | None = None, role: Role | None = None):
    return users.list_all(area_id=area_id, role=role)


@router.post("", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, admin: AdminUser, session: SessionDep, users: UsersDep, audit: AuditDep):
    email = body.email.lower()
    if users.get_by_email(email):
        raise HTTPException(409, EMAIL_TAKEN)
    with (
        conflict_on_integrity(session, EMAIL_TAKEN, "ix_users_email"),
        conflict_on_integrity(session, "An assigned area no longer exists", "user_areas_area_id_fkey"),
    ):
        user = users.add(User(email=email, name=body.name, role=body.role, password_hash=hash_password(body.password)))
        _set_areas(users, user, body.area_ids)
        audit.record("user_created", user_id=admin.id, detail=f"user {user.id}")
        session.commit()
    return user


@router.get("/{user_id}", response_model=UserOut)
def get_user(user_id: int, _: AdminUser, users: UsersDep):
    user = users.get(user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    return user


@router.put("/{user_id}", response_model=UserOut)
def update_user(
    user_id: int, body: UserUpdate, admin: AdminUser, session: SessionDep, users: UsersDep, tokens: TokensDep, audit: AuditDep
):
    user = users.get(user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    if user.id == admin.id and body.role != Role.admin:
        raise HTTPException(400, "You cannot remove your own administrator role")
    email = body.email.lower()
    other = users.get_by_email(email)
    if other is not None and other.id != user.id:
        raise HTTPException(409, EMAIL_TAKEN)
    with (
        conflict_on_integrity(session, EMAIL_TAKEN, "ix_users_email"),
        conflict_on_integrity(session, "An assigned area no longer exists", "user_areas_area_id_fkey"),
    ):
        user.email, user.name, user.role = email, body.name, body.role
        _set_areas(users, user, body.area_ids)
        if body.password:
            user.password_hash = hash_password(body.password)
            tokens.revoke_all_for_user(user.id)
        audit.record("user_updated", user_id=admin.id, detail=f"user {user.id}")
        session.commit()
    return user


@router.delete("/{user_id}", status_code=204)
def delete_user(user_id: int, admin: AdminUser, session: SessionDep, users: UsersDep, audit: AuditDep):
    user = users.get(user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    if user.id == admin.id:
        raise HTTPException(400, "You cannot delete your own account")
    users.delete(user)  # refresh tokens are deleted by the database (ON DELETE CASCADE)
    audit.record("user_deleted", user_id=admin.id, detail=f"user {user_id}")
    session.commit()
    return None
