# app/schemas

## Overview
Pydantic V2 request/response schemas. Convention: API-facing `*Create`, server-side `*CreateInternal` (adds fields resolved by the server, used with FastCRUD `create()`), `*Update`, and `*Read` (`from_attributes=True`).

## Interface
- `user.py`: `UserBase`, `UserCreate` (password 8-128 chars), `UserCreateInternal` (`hashed_password`), `UserUpdate` (required `current_password`, optional `email` and `password`; rejects unknown fields, explicit nulls and an empty change), `UserRead`.
- `chat_session.py`: `SessionCreate` (`title` max 255, default "New Chat"), `SessionCreateInternal` (adds `user_id`), `SessionUpdate`, `SessionRead`.
- `message.py`: `MessageCreate` (`role` Literal `user`/`assistant`/`system`, `content` min length 1), `MessageCreateInternal` (adds `session_id`, `user_id`, `embedding`, `embedding_truncated`), `MessageRead`.
- `token.py`: `Token` (`token_type` default `bearer`), `TokenData` (`username_or_email`), `TokenBlacklistCreate`.
- `__init__.py` re-exports all of the above except `UserBase`.

## Invariants
- `user_id` is absent from API-facing `MessageCreate` and `SessionCreate`; it exists only on the `*Internal` schemas, so clients cannot set it.
- `UserRead` does not expose the password or hash.
- `UserBase.username` is 3-100 chars; `email` is `EmailStr`.
- `MessageRead` does not include `user_id` or `embedding`.

## Side Effects
- None (pure data models; no I/O).

## Verification
- Run: `uv run pytest`
