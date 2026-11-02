"""Login, token check and refresh: who may act, and with which tokens."""

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from jose import jwt

from app.core.db import get_db
from app.core.security import create_access_token, create_refresh_token, hash_password, token_claims
from app.main import app

PASSWORD = "correct-horse-battery"
VARYING_HEADERS = {"x-request-id", "x-process-time"}


async def _fake_db():
    yield object()


@pytest.fixture
def user(monkeypatch):
    row = {
        "id": uuid4(),
        "username": "owner",
        "email": "owner@example.com",
        "hashed_password": hash_password(PASSWORD),
        "is_active": True,
        "token_version": 0,
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
    }

    async def fake_get(db, username=None, email=None):
        return row if username == row["username"] or email == row["email"] else None

    async def not_blacklisted(db, token):
        return False

    monkeypatch.setattr("app.core.security.user_crud.get", fake_get)
    monkeypatch.setattr("app.core.security.token_blacklist_crud.exists", not_blacklisted)
    app.dependency_overrides[get_db] = _fake_db
    yield row
    app.dependency_overrides.clear()


def _client(**kwargs):
    return AsyncClient(transport=ASGITransport(app=app), base_url="https://test", **kwargs)


async def _login(password=PASSWORD):
    async with _client() as client:
        return await client.post("/api/v1/login", data={"username": "owner", "password": password})


async def _me(access_token):
    async with _client() as client:
        return await client.get("/api/v1/user/me", headers={"Authorization": f"Bearer {access_token}"})


async def _refresh(refresh_token):
    async with _client(cookies={"refresh_token": refresh_token}) as client:
        return await client.post("/api/v1/refresh")


@pytest.mark.asyncio
async def test_active_user_can_log_in_and_use_tokens(user):
    login = await _login()
    assert login.status_code == 200

    assert (await _me(login.json()["access_token"])).status_code == 200

    refreshed = await _refresh(create_refresh_token(data={"sub": user["username"]}))
    assert refreshed.status_code == 200
    assert (await _me(refreshed.json()["access_token"])).status_code == 200


@pytest.mark.asyncio
async def test_deactivated_login_matches_a_wrong_password_exactly(user):
    user["is_active"] = False

    deactivated = await _login()
    wrong_password = await _login(password="not-the-password")

    assert deactivated.status_code == 401
    assert deactivated.content == wrong_password.content

    # Every header except the per-request ids and timing must match too.
    def comparable(response):
        return {k: v for k, v in response.headers.items() if k not in VARYING_HEADERS}

    assert comparable(deactivated) == comparable(wrong_password)


@pytest.mark.asyncio
async def test_deactivated_user_cannot_use_an_existing_access_token(user):
    token = create_access_token(data={"sub": user["username"]})
    user["is_active"] = False

    response = await _me(token)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_deactivated_user_cannot_refresh(user):
    token = create_refresh_token(data={"sub": user["username"]})
    user["is_active"] = False

    assert (await _refresh(token)).status_code == 401


@pytest.mark.asyncio
async def test_token_for_unknown_user_is_rejected_at_check_and_refresh(user):
    assert (await _me(create_access_token(data={"sub": "nobody"}))).status_code == 401
    assert (await _refresh(create_refresh_token(data={"sub": "nobody"}))).status_code == 401


@pytest.mark.asyncio
async def test_login_tokens_carry_the_current_version(user):
    user["token_version"] = 7

    login = await _login()

    assert jwt.get_unverified_claims(login.json()["access_token"])["tv"] == 7
    assert (await _me(login.json()["access_token"])).status_code == 200


@pytest.mark.asyncio
async def test_older_token_version_is_rejected_at_check_and_refresh(user):
    access = create_access_token(data=token_claims(user))
    refresh = create_refresh_token(data=token_claims(user))

    user["token_version"] += 1

    assert (await _me(access)).status_code == 401
    assert (await _refresh(refresh)).status_code == 401


@pytest.mark.asyncio
async def test_login_straight_after_a_version_bump_works(user):
    user["token_version"] += 1

    login = await _login()

    assert (await _me(login.json()["access_token"])).status_code == 200


@pytest.mark.asyncio
async def test_refresh_keeps_the_current_version(user):
    user["token_version"] = 3

    refreshed = await _refresh(create_refresh_token(data=token_claims(user)))

    assert jwt.get_unverified_claims(refreshed.json()["access_token"])["tv"] == 3


@pytest.mark.asyncio
async def test_token_without_the_claim_counts_as_version_zero(user):
    legacy = create_access_token(data={"sub": user["username"]})
    assert (await _me(legacy)).status_code == 200

    user["token_version"] = 1
    assert (await _me(legacy)).status_code == 401


@pytest.mark.asyncio
async def test_token_subject_is_not_matched_against_emails(user):
    assert (await _me(create_access_token(data={"sub": user["email"]}))).status_code == 401
