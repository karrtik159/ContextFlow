"""User profile route tests: self-only changes guarded by the current password."""

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_current_user
from app.core.db import get_db
from app.core.security import hash_password, verify_password
from app.main import app

USER_ID = uuid4()
CURRENT_PASSWORD = "correct-horse-battery"


async def _fake_db():
    yield object()


@pytest.fixture
def signed_in():
    user = {
        "id": USER_ID,
        "username": "owner",
        "email": "owner@example.com",
        "hashed_password": hash_password(CURRENT_PASSWORD),
    }

    async def _current_user():
        return user

    app.dependency_overrides[get_current_user] = _current_user
    app.dependency_overrides[get_db] = _fake_db
    yield user
    app.dependency_overrides.clear()


@pytest.fixture
def captured_update(monkeypatch):
    captured = {}

    async def fake_update(db, object, schema_to_select, return_as_model, id):
        captured.update(object=object, id=id)
        return {
            "id": USER_ID,
            "username": "owner",
            "email": object.get("email", "owner@example.com"),
            "is_active": True,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }

    monkeypatch.setattr("app.api.v1.users.user_crud.update", fake_update)
    monkeypatch.setattr("app.api.v1.users.check_rate_limit", lambda key, *, limit: None)
    return captured


async def _patch_me(body):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.patch("/api/v1/user/me", json=body)


@pytest.mark.asyncio
async def test_patch_me_rejects_anonymous_callers():
    response = await _patch_me({"current_password": "x", "email": "new@example.com"})
    assert response.status_code == 401


@pytest.mark.parametrize("method", ["get", "patch"])
@pytest.mark.asyncio
async def test_routes_by_user_id_are_gone(signed_in, method):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await getattr(client, method)(f"/api/v1/user/{uuid4()}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_change_email_targets_the_token_user(signed_in, captured_update):
    response = await _patch_me({"current_password": CURRENT_PASSWORD, "email": "new@example.com"})

    assert response.status_code == 200
    assert captured_update["id"] == USER_ID
    assert captured_update["object"] == {"email": "new@example.com"}


@pytest.mark.asyncio
async def test_change_password_stores_only_a_hash(signed_in, captured_update):
    response = await _patch_me({"current_password": CURRENT_PASSWORD, "password": "a-brand-new-password"})

    assert response.status_code == 200
    update = captured_update["object"]
    assert "password" not in update
    assert "current_password" not in update
    assert verify_password("a-brand-new-password", update["hashed_password"])


@pytest.mark.parametrize("wrong", ["short", "a-long-but-wrong-password"])
@pytest.mark.asyncio
async def test_wrong_current_password_is_403(signed_in, captured_update, wrong):
    response = await _patch_me({"current_password": wrong, "email": "new@example.com"})

    assert response.status_code == 403
    assert captured_update == {}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"email": "new@example.com"}, id="missing-current-password"),
        pytest.param({"current_password": CURRENT_PASSWORD}, id="no-change"),
        pytest.param({"current_password": CURRENT_PASSWORD, "password": None}, id="null-password"),
        pytest.param({"current_password": CURRENT_PASSWORD, "email": None}, id="null-email"),
        pytest.param({"current_password": CURRENT_PASSWORD, "is_active": False}, id="unknown-is-active"),
        pytest.param({"current_password": CURRENT_PASSWORD, "username": "new-name"}, id="unknown-username"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_change_is_422_and_writes_nothing(signed_in, captured_update, body):
    response = await _patch_me(body)

    assert response.status_code == 422
    assert captured_update == {}


@pytest.mark.asyncio
async def test_rate_limit_applies_before_the_password_check(signed_in, monkeypatch):
    from fastapi import HTTPException

    calls = []

    def over_limit(key, *, limit):
        calls.append((key, limit))
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Slow down.")

    monkeypatch.setattr("app.api.v1.users.check_rate_limit", over_limit)

    response = await _patch_me({"current_password": "wrong", "email": "new@example.com"})

    assert response.status_code == 429
    assert calls == [(f"user_update:{USER_ID}", 5)]
