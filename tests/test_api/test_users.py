"""User profile route tests: self-only changes guarded by the current password."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import IntegrityError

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
        "token_version": 4,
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

    async def no_duplicate(db, **filters):
        return False

    monkeypatch.setattr("app.api.v1.users.user_crud.update", fake_update)
    monkeypatch.setattr("app.api.v1.users.user_crud.exists", no_duplicate)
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
    assert update["token_version"] == 5
    cookie = response.headers["set-cookie"]
    assert cookie.startswith('refresh_token=""') and "Max-Age=0" in cookie


@pytest.mark.asyncio
async def test_email_change_revokes_nothing(signed_in, captured_update):
    response = await _patch_me({"current_password": CURRENT_PASSWORD, "email": "new@example.com"})

    assert "token_version" not in captured_update["object"]
    assert "set-cookie" not in response.headers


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


def _integrity_error(sqlstate):
    return IntegrityError("UPDATE users", {}, SimpleNamespace(sqlstate=sqlstate))


async def _register(body):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/v1/user", json=body)


NEW_USER = {"email": "new@example.com", "username": "new-user", "password": "a-long-password"}


@pytest.mark.asyncio
async def test_change_to_taken_email_is_409(signed_in, captured_update, monkeypatch):
    async def taken(db, **filters):
        return True

    monkeypatch.setattr("app.api.v1.users.user_crud.exists", taken)

    response = await _patch_me({"current_password": CURRENT_PASSWORD, "email": "taken@example.com"})

    assert response.status_code == 409
    assert captured_update == {}


@pytest.mark.asyncio
async def test_own_email_is_not_a_conflict(signed_in, captured_update, monkeypatch):
    async def fail(db, **filters):
        raise AssertionError("the User's own email needs no duplicate check")

    monkeypatch.setattr("app.api.v1.users.user_crud.exists", fail)

    response = await _patch_me({"current_password": CURRENT_PASSWORD, "email": signed_in["email"]})

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_duplicate_check_needs_the_right_password(signed_in, captured_update, monkeypatch):
    async def fail(db, **filters):
        raise AssertionError("emails must not be probed without the current password")

    monkeypatch.setattr("app.api.v1.users.user_crud.exists", fail)

    response = await _patch_me({"current_password": "wrong", "email": "taken@example.com"})

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_lost_race_on_email_is_409(signed_in, captured_update, monkeypatch):
    async def lost_race(*a, **k):
        raise _integrity_error("23505")

    monkeypatch.setattr("app.api.v1.users.user_crud.update", lost_race)

    response = await _patch_me({"current_password": CURRENT_PASSWORD, "email": "taken@example.com"})

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_other_constraint_errors_are_not_reported_as_conflicts(signed_in, captured_update, monkeypatch):
    async def not_null(*a, **k):
        raise _integrity_error("23502")

    monkeypatch.setattr("app.api.v1.users.user_crud.update", not_null)

    with pytest.raises(IntegrityError):
        await _patch_me({"current_password": CURRENT_PASSWORD, "email": "new@example.com"})


@pytest.mark.parametrize(
    ("email_taken", "username_taken", "detail"),
    [(True, False, "Email already registered"), (False, True, "Username already taken")],
)
@pytest.mark.asyncio
async def test_register_with_taken_value_is_409(monkeypatch, email_taken, username_taken, detail):
    async def fake_get(db, email):
        return {"id": uuid4()} if email_taken else None

    async def fake_exists(db, username):
        return username_taken

    monkeypatch.setattr("app.api.v1.users.user_crud.get", fake_get)
    monkeypatch.setattr("app.api.v1.users.user_crud.exists", fake_exists)
    app.dependency_overrides[get_db] = _fake_db
    try:
        response = await _register(NEW_USER)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 409
    assert response.json()["detail"] == detail


@pytest.mark.asyncio
async def test_register_lost_race_is_409(monkeypatch):
    async def fake_get(db, email):
        return None

    async def fake_exists(db, username):
        return False

    async def lost_race(*a, **k):
        raise _integrity_error("23505")

    monkeypatch.setattr("app.api.v1.users.user_crud.get", fake_get)
    monkeypatch.setattr("app.api.v1.users.user_crud.exists", fake_exists)
    monkeypatch.setattr("app.api.v1.users.user_crud.create", lost_race)
    app.dependency_overrides[get_db] = _fake_db
    try:
        response = await _register(NEW_USER)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_rate_limit_applies_before_the_password_check(signed_in, monkeypatch):
    calls = []

    def over_limit(key, *, limit):
        calls.append((key, limit))
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Slow down.")

    monkeypatch.setattr("app.api.v1.users.check_rate_limit", over_limit)

    response = await _patch_me({"current_password": "wrong", "email": "new@example.com"})

    assert response.status_code == 429
    assert calls == [(f"user_update:{USER_ID}", 5)]
