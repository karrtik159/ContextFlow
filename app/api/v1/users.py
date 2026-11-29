"""
User CRUD endpoints.

Adapted to match benavlabs/FastAPI-boilerplate for standard User ops.
"""

import asyncio

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy.exc import IntegrityError

from app.api.deps import CurrentUser, DBSession
from app.core.rate_limit import check_rate_limit
from app.core.security import hash_password, verify_password
from app.schemas.user import UserCreate, UserCreateInternal, UserRead, UserUpdate
from app.services.crud import user_crud

router = APIRouter(tags=["users"])

# Each attempt verifies a password, so this also bounds guessing with a stolen token.
PROFILE_UPDATE_RPM = 5

POSTGRES_UNIQUE_VIOLATION = "23505"


def _conflict_or_reraise(exc: IntegrityError, detail: str) -> HTTPException:
    """Turn a lost uniqueness race into a 409; any other constraint error stays an error.

    The pre-checks give specific messages, but only the database constraint is a
    guarantee. The exception text can carry row values, so it is never surfaced.
    """
    if getattr(exc.orig, "sqlstate", None) != POSTGRES_UNIQUE_VIOLATION:
        raise exc
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)


@router.post("/user", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def create_user(payload: UserCreate, db: DBSession):
    """Register a new user."""
    existing = await user_crud.get(db, email=payload.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    if await user_crud.exists(db, username=payload.username):
        raise HTTPException(status_code=409, detail="Username already taken")

    internal = UserCreateInternal(
        email=payload.email,
        username=payload.username,
        hashed_password=await asyncio.to_thread(hash_password, payload.password),
    )
    try:
        new_user = await user_crud.create(
            db,
            object=internal,
            schema_to_select=UserRead,
            return_as_model=True,
        )
    except IntegrityError as exc:
        raise _conflict_or_reraise(exc, "Email or username already registered") from None
    return new_user


@router.get("/user/me", response_model=UserRead)
async def get_users_me(current_user: CurrentUser):
    """Return the currently authenticated user's profile."""
    return UserRead.model_validate(current_user)


@router.patch("/user/me", response_model=UserRead)
async def update_users_me(payload: UserUpdate, response: Response, db: DBSession, current_user: CurrentUser):
    """Change the authenticated user's email or password.

    `current_password` is required so a stolen token alone cannot take over the User.
    A password change rejects every older token, including this request's, so the
    client must log in again. An email change revokes nothing.
    """
    user_id = current_user["id"]
    check_rate_limit(f"user_update:{user_id}", limit=PROFILE_UPDATE_RPM)

    password_ok = await asyncio.to_thread(
        verify_password, payload.current_password, current_user["hashed_password"]
    )
    if not password_ok:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Current password is incorrect.")

    update_data = payload.model_dump(exclude_unset=True, exclude={"current_password"})
    password_changed = "password" in update_data
    if password_changed:
        update_data["hashed_password"] = await asyncio.to_thread(hash_password, update_data.pop("password"))
        update_data["token_version"] = current_user["token_version"] + 1

    new_email = update_data.get("email")
    if new_email and new_email != current_user["email"] and await user_crud.exists(db, email=new_email):
        raise HTTPException(status_code=409, detail="Email already registered")

    try:
        updated = await user_crud.update(
            db,
            object=update_data,
            schema_to_select=UserRead,
            return_as_model=True,
            id=user_id,
        )
    except IntegrityError as exc:
        raise _conflict_or_reraise(exc, "Email already registered") from None

    if password_changed:
        # /logout can't clear this httpOnly cookie once the access token is dead.
        response.delete_cookie(key="refresh_token", httponly=True, secure=True, samesite="lax")
    return updated
