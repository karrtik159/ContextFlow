# app/api/v1

## Overview
Version-1 HTTP adapters. Each module defines one `APIRouter`; `app/api/router.py` mounts them all under `/api/v1`. Handlers are thin: scope resolution and request/response shaping live here, orchestration lives in `app/services/*`. The RAG orchestration order is documented in the repo-level CLAUDE.md; this file records only what the code shows.

## Interface
| Module | Router prefix | Routes (method path) |
|---|---|---|
| `login.py` | none | `POST /login` (`login_for_access_token`, OAuth2 form), `POST /refresh` (`refresh_access_token`, reads `refresh_token` cookie) |
| `logout.py` | none | `POST /logout` (`logout`, requires `CurrentUser`) |
| `users.py` | none | `POST /user` (`create_user`, open for registration), `GET /user/me` (`get_users_me`, requires `CurrentUser`), `PATCH /user/me` (`update_users_me`, requires `CurrentUser` and `current_password`) |
| `chat.py` | `/chat` | `POST /chat/sessions`, `GET /chat/sessions/{session_id}/messages` (`list_messages`), `POST /chat/sessions/{session_id}/messages`; all require `CurrentUser` |
| `livekit_rooms.py` | `/livekit` | `POST /livekit/token` (`create_room_token`; models `TokenRequest`, `TokenResponse`) |
| `rag.py` | `/rag` | `POST /rag/query` (`rag_query`), `GET /rag/usage` (`rag_usage`); models `RAGQueryRequest`, `RAGQueryResponse`, `Citation`, `UsageSummaryResponse` |
| `memory.py` | `/memories` | `POST /memories/add`, `POST /memories/search`, `GET /memories/{user_id}`; models `MemoryAddRequest`, `MemorySearchRequest`, `MemoryResponse` |
| `context.py` | `/context` | `POST /context/prefetch` (`prefetch_context`; models `PrefetchRequest`, `PrefetchResponse`) |
| `documents.py` | `/documents` | `POST /documents` (`ingest`), `GET /documents` (`list_owned`), `DELETE /documents/{document_id}` (`delete`), `PUT /documents/{document_id}` (`replace`); `MAX_DOCUMENT_CHARS = 1_000_000`; schemas below |

`documents.py` schemas (pydantic `BaseModel`):
| Model | Fields |
|---|---|
| `DocumentIngestRequest` | `text: str` (`min_length=1`, `max_length=MAX_DOCUMENT_CHARS`), `title: str \| None` (`max_length=512`, default `None`), `source_uri: str \| None` (default `None`), `content_type: str` (default `"text/plain"`, `max_length=128`), `user_id: str \| None` (default `None`; description says only an internal service caller may set it) |
| `DocumentIngestResponse` | `document_id: uuid.UUID`, `chunk_count: int`, `token_count: int`, `deduplicated: bool` (identical content already ingested for this user), `hard_split_chunks: int` (chunks cut mid-sentence for lack of usable structure). Returned by both `POST /documents` (201) and `PUT /documents/{document_id}` |
| `DocumentSummary` | `document_id: uuid.UUID`, `title: str \| None`, `source_uri: str \| None`, `content_type: str`, `status: str`, `token_count: int \| None`, `chunk_count: int`, `created_at: datetime` |
| `DocumentListResponse` | `documents: list[DocumentSummary]` |
| `DocumentReplaceRequest` | Same fields, defaults and constraints as `DocumentIngestRequest`; docstring: total replacement, nothing inherited from the old version |

`rag_query` response carries `routed_to`, `outcome`, `reason`, `grounded`, `run_id`, `trace_id`, `citations`. `routed_to` values set in this file: `direct`, `cache`, `direct_fallback`, plus `outcome.routed_to` from `answer_knowledge_query` [rag.py:rag_query].

## Invariants
- Scope for `rag`, `context`, `documents`: `resolve_rag_user_id(request_user_id, user, is_service_request)` decides tenant scope; `/rag/query`, `/rag/usage` and all `/documents` routes raise 401 when it returns `None` [rag.py:rag_query, rag.py:rag_usage, documents.py:_resolve_owner_id].
- `/context/prefetch` returns 401 only when there is no service token and no user; a service call with no user id gets a placeholder `context` string, not an error [context.py:prefetch_context].
- A `session_id` on RAG and chat routes must exist (404) and belong to the resolved user (403) [deps.py:resolve_owned_session_id].
- Documents: unparseable resolved scope returns 400 (fail closed); other tenants' documents return 404; every successful mutation calls `corpus_changed`, except an ingest that was deduplicated [documents.py:_resolve_owner_id, ingest, delete, replace].
- `check_rate_limit` keys: `rag:{user_id}` on `/rag/query`; `documents:{owner_id}` on document ingest and replace; `chat:{user_id}` on Message creation, after the ownership check and before embedding; `user_update:{user_id}` on `PATCH /user/me` at 5 per minute, before the password check [rag.py:rag_query, documents.py:ingest, replace, chat.py:create_message, users.py:update_users_me].
- `/livekit/token`, `/memories/*`: JWT required (`CurrentUser`); a body `user_id` that differs from the token user returns 403 [livekit_rooms.py:create_room_token, memory.py:_resolve_memory_user_id]. LiveKit returns 503 if `LIVEKIT_URL` or `LIVEKIT_API_KEY` is unset.
- `chat.create_session` and `chat.create_message` take `user_id` from the token, never from the client; Message content is capped at 32,000 characters; embeddings are bounded with `head_within_token_budget` and `embedding_truncated` is recorded [chat.py:create_message].
- Prefetch errors are logged and returned as a generic 500 `"Context prefetch failed."` [context.py:prefetch_context].
- `PATCH /user/me` changes `email` or `password` only. `username` is fixed because tokens carry it, so a freed name could otherwise inherit older tokens. Unknown fields, explicit nulls and an empty change return 422; a wrong `current_password` returns 403 [schemas/user.py:UserUpdate, users.py:update_users_me].
- A password change adds one to `users.token_version`, which rejects every older token, including the caller's. It returns 200, clears the `refresh_token` cookie, and the client must log in again. An email change revokes nothing [users.py:update_users_me].
- A duplicate email or username returns 409, including when the database constraint catches a race; other constraint errors are not reported as conflicts [users.py:_conflict_or_reraise].
- Observed gap: memory endpoints include `str(exc)` in 500 detail [memory.py].

## Side Effects
- `rag_query` queues `BackgroundTasks`: `persist_conversation`, `populate_semantic_cache` (when `outcome.cacheable`), `persist_trace` (when a trace exists), and `_process_memory_background` (MemoryCrew via `asyncio.to_thread`) when `_memory_worthy`; increments `rag.*` and `memory_crew.*` counters [rag.py].
- Streaming direct chat returns `StreamingResponse` (`text/plain`) and queues the record after the stream ends [rag.py:rag_query].
- `memory.py` calls Mem0 via `asyncio.to_thread` (`Mem0Service.add_memory`, `search_memories`, `get_all_memories`).
- `login` sets an httpOnly, secure, `samesite=lax` `refresh_token` cookie; `logout` blacklists access and refresh tokens (DB write) and deletes the cookie.
- `users.create_user` / `update_users_me` write hashed passwords via `hash_password`, run with `asyncio.to_thread`.
- `documents` embed and write Document/Chunk rows and bump the Corpus Epoch inside the request transaction.
- `chat.py` writes sessions/messages and calls the embedding service.

## Verification
- Run: `uv run pytest`
