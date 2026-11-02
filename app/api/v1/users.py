"""
User CRUD endpoints.

Adapted to match benavlabs/FastAPI-boilerplate for standard User ops.
"""

import asyncio

from fastapi import APIRouter, HTTPException, status

from app.api.deps import CurrentUser, DBSession
from app.core.rate_limit import check_rate_limit
from app.core.security import hash_password, verify_password
from app.schemas.user import UserCreate, UserCreateInternal, UserRead, UserUpdate
from app.services.crud import user_crud

router = APIRouter(tags=["users"])

# Each attempt verifies a password, so this also bounds guessing with a stolen token.
PROFILE_UPDATE_RPM = 5


@router.post("/user", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def create_user(payload: UserCreate, db: DBSession):
    """Register a new user."""
    existing = await user_crud.get(db, email=payload.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    internal = UserCreateInternal(
        email=payload.email,
        username=payload.username,
        hashed_password=await asyncio.to_thread(hash_password, payload.password),
    )
    new_user = await user_crud.create(
        db,
        object=internal,
        schema_to_select=UserRead,
        return_as_model=True,
    )
    return new_user


@router.get("/user/me", response_model=UserRead)
async def get_users_me(current_user: CurrentUser):
    """Return the currently authenticated user's profile."""
    return UserRead.model_validate(current_user)


@router.patch("/user/me", response_model=UserRead)
async def update_users_me(payload: UserUpdate, db: DBSession, current_user: CurrentUser):
    """Change the authenticated user's email or password.

    `current_password` is required so a stolen token alone cannot take over the User.
    """
    user_id = current_user["id"]
    check_rate_limit(f"user_update:{user_id}", limit=PROFILE_UPDATE_RPM)

    password_ok = await asyncio.to_thread(
        verify_password, payload.current_password, current_user["hashed_password"]
    )
    if not password_ok:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Current password is incorrect.")

    update_data = payload.model_dump(exclude_unset=True, exclude={"current_password"})
    if "password" in update_data:
        update_data["hashed_password"] = await asyncio.to_thread(hash_password, update_data.pop("password"))

    return await user_crud.update(
        db,
        object=update_data,
        schema_to_select=UserRead,
        return_as_model=True,
        id=user_id,
    )
