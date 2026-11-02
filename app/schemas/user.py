"""
Pydantic V2 schemas for User — Create / Update / Read.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator


class UserBase(BaseModel):
    """Shared fields across all user schemas."""

    email: EmailStr
    username: str = Field(min_length=3, max_length=100)


class UserCreate(UserBase):
    """API-facing schema — used for request validation."""

    password: str = Field(min_length=8, max_length=128)


class UserCreateInternal(UserBase):
    """Internal schema — maps directly to ORM columns for FastCRUD create()."""

    hashed_password: str


class UserUpdate(BaseModel):
    """A User's change to their own profile.

    `username` is not changeable because tokens carry it: a freed name could be
    registered by someone else, and older tokens would then resolve to them.
    Unknown fields are rejected so a dropped field cannot return a false 200.
    """

    model_config = ConfigDict(extra="forbid")

    # No min_length: a short wrong value must get the wrong-password 403, not a 422.
    current_password: str = Field(max_length=128)
    email: EmailStr | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)

    @model_validator(mode="after")
    def require_a_real_change(self) -> "UserUpdate":
        changes = self.model_fields_set - {"current_password"}
        if not changes:
            raise ValueError("Provide at least one field to change.")
        if any(getattr(self, field) is None for field in changes):
            raise ValueError("Changed fields cannot be null.")
        return self


class UserRead(UserBase):
    """Response schema — never exposes password."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    is_active: bool
    created_at: datetime
    updated_at: datetime
