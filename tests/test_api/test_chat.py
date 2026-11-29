"""
Chat message write-path tests.

Phase 9 changed the write path: a message's tenant scope is the SESSION's
owner, resolved server-side and denormalized onto the row, and the embedding
input is bounded to the model's token ceiling rather than silently truncated.
The db fake therefore has to answer `db.get(ChatSession, ...)`.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.api.v1.chat import create_message, create_session, list_messages
from app.main import app
from app.schemas.chat_session import SessionCreate
from app.schemas.message import MessageCreate

OWNER_ID = uuid4()


class _FakeDb:
    """Minimal AsyncSession surface create_message touches: get()."""

    def __init__(self, session):
        self._session = session

    async def get(self, model, pk):
        return self._session


def _session(session_id=None, user_id=OWNER_ID):
    return SimpleNamespace(id=session_id or uuid4(), user_id=user_id)


OWNER = {"id": OWNER_ID, "username": "owner"}
OTHER_USER = {"id": uuid4(), "username": "other"}


@pytest.mark.asyncio
async def test_create_message_embeds_user_message(monkeypatch):
    captured = {}

    async def fake_embed_text_async_safe(content):
        captured["embedded_content"] = content
        return [0.1, 0.2, 0.3]

    async def fake_create(db, object, schema_to_select, return_as_model):
        captured["object"] = object
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("app.api.v1.chat.embed_text_async_safe", fake_embed_text_async_safe)
    monkeypatch.setattr("app.api.v1.chat.message_crud.create", fake_create)

    session_id = uuid4()
    await create_message(
        session_id,
        MessageCreate(role="user", content="Remember that I prefer concise deployment checklists."),
        db=_FakeDb(_session(session_id)),
        current_user=OWNER,
    )

    assert captured["embedded_content"] == "Remember that I prefer concise deployment checklists."
    assert captured["object"].session_id == session_id
    assert captured["object"].embedding == [0.1, 0.2, 0.3]
    # Phase 9: the row is stamped with the session's owner, server-side.
    assert captured["object"].user_id == OWNER_ID
    assert captured["object"].embedding_truncated is False


@pytest.mark.asyncio
async def test_create_message_does_not_embed_system_message(monkeypatch):
    captured = {}

    async def fail_embed_text_async_safe(content):
        raise AssertionError("system messages should not be embedded")

    async def fake_create(db, object, schema_to_select, return_as_model):
        captured["object"] = object
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("app.api.v1.chat.embed_text_async_safe", fail_embed_text_async_safe)
    monkeypatch.setattr("app.api.v1.chat.message_crud.create", fake_create)

    await create_message(
        uuid4(),
        MessageCreate(role="system", content="Internal instruction."),
        db=_FakeDb(_session()),
        current_user=OWNER,
    )

    assert captured["object"].embedding is None
    assert captured["object"].user_id == OWNER_ID


@pytest.mark.asyncio
async def test_create_message_404s_for_unknown_session(monkeypatch):
    async def fake_create(*a, **k):
        raise AssertionError("must not write a message for a session that does not exist")

    monkeypatch.setattr("app.api.v1.chat.message_crud.create", fake_create)

    with pytest.raises(HTTPException) as excinfo:
        await create_message(
            uuid4(),
            MessageCreate(role="user", content="hi"),
            db=_FakeDb(None),
            current_user=OWNER,
        )
    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_create_message_budgets_an_oversized_body(monkeypatch):
    """A message over the embedding ceiling is embedded from a head and flagged,
    not silently truncated by the encoder (invariant 6)."""
    from app.core.config import settings

    captured = {}

    async def fake_embed_text_async_safe(content):
        captured["embedded_content"] = content
        return [0.1]

    async def fake_create(db, object, schema_to_select, return_as_model):
        captured["object"] = object
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("app.api.v1.chat.embed_text_async_safe", fake_embed_text_async_safe)
    monkeypatch.setattr("app.api.v1.chat.message_crud.create", fake_create)
    # A tiny ceiling forces the budget path without needing a huge string.
    monkeypatch.setattr(settings, "EMBEDDING_MAX_TOKENS", 3)

    long_body = "word " * 200
    await create_message(
        uuid4(),
        MessageCreate(role="user", content=long_body),
        db=_FakeDb(_session()),
        current_user=OWNER,
    )

    assert captured["object"].embedding_truncated is True
    assert len(captured["embedded_content"]) < len(long_body)
    # What was embedded is the head that fit, not the whole body.
    assert captured["embedded_content"] == long_body[: len(captured["embedded_content"])]


@pytest.mark.asyncio
async def test_create_message_rejects_other_users_session_before_embedding(monkeypatch):
    async def fail(*a, **k):
        raise AssertionError("must not embed or write for another User's session")

    monkeypatch.setattr("app.api.v1.chat.embed_text_async_safe", fail)
    monkeypatch.setattr("app.api.v1.chat.message_crud.create", fail)

    with pytest.raises(HTTPException) as excinfo:
        await create_message(
            uuid4(),
            MessageCreate(role="user", content="hi"),
            db=_FakeDb(_session()),
            current_user=OTHER_USER,
        )
    assert excinfo.value.status_code == 403


@pytest.mark.asyncio
async def test_create_message_rate_limit_blocks_before_embedding(monkeypatch):
    async def fail(*a, **k):
        raise AssertionError("must not embed once the User is over the limit")

    def over_limit(key):
        assert key == f"chat:{OWNER_ID}"
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Slow down.")

    monkeypatch.setattr("app.api.v1.chat.embed_text_async_safe", fail)
    monkeypatch.setattr("app.api.v1.chat.check_rate_limit", over_limit)

    with pytest.raises(HTTPException) as excinfo:
        await create_message(
            uuid4(),
            MessageCreate(role="user", content="hi"),
            db=_FakeDb(_session()),
            current_user=OWNER,
        )
    assert excinfo.value.status_code == 429


@pytest.mark.asyncio
async def test_list_messages_rejects_other_users_session(monkeypatch):
    async def fail(*a, **k):
        raise AssertionError("must not read another User's Messages")

    monkeypatch.setattr("app.api.v1.chat.message_crud.get_multi", fail)

    with pytest.raises(HTTPException) as excinfo:
        await list_messages(uuid4(), db=_FakeDb(_session()), current_user=OTHER_USER)
    assert excinfo.value.status_code == 403


@pytest.mark.asyncio
async def test_list_messages_404s_for_unknown_session(monkeypatch):
    with pytest.raises(HTTPException) as excinfo:
        await list_messages(uuid4(), db=_FakeDb(None), current_user=OWNER)
    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_list_messages_returns_owned_messages(monkeypatch):
    session_id = uuid4()

    async def fake_get_multi(db, schema_to_select, return_as_model, session_id):
        return {"data": ["message"], "total_count": 1}

    monkeypatch.setattr("app.api.v1.chat.message_crud.get_multi", fake_get_multi)

    assert await list_messages(session_id, db=_FakeDb(_session(session_id)), current_user=OWNER) == ["message"]


@pytest.mark.asyncio
async def test_create_session_uses_authenticated_user(monkeypatch):
    captured = {}

    async def fake_create(db, object, schema_to_select, return_as_model):
        captured["object"] = object
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("app.api.v1.chat.session_crud.create", fake_create)

    await create_session(SessionCreate(title="Mine"), db=_FakeDb(None), current_user=OWNER)

    assert captured["object"].user_id == OWNER_ID


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/api/v1/chat/sessions"),
        ("get", f"/api/v1/chat/sessions/{uuid4()}/messages"),
        ("post", f"/api/v1/chat/sessions/{uuid4()}/messages"),
    ],
)
@pytest.mark.asyncio
async def test_chat_routes_reject_anonymous_callers(method, path):
    kwargs = {} if method == "get" else {"json": {"role": "user", "content": "hi", "title": "x"}}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await getattr(client, method)(path, **kwargs)
    assert response.status_code == 401


def test_message_content_has_a_size_cap():
    with pytest.raises(ValidationError):
        MessageCreate(role="user", content="x" * 32_001)
