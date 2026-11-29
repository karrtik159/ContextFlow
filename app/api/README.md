# app/api

## Overview
HTTP layer. `router.py` composes the v1 routers; `deps.py` holds shared FastAPI dependencies and the authoritative tenant-scope resolver used by the RAG, context and document routes.

## Interface
- Subdirectory: [v1](./v1/README.md) - all route modules.
- `router.py`: `api_router = APIRouter(prefix="/api/v1")`, including login, logout, users, chat, livekit, rag, memory, context, documents routers in that order.
- `deps.py`:
  - `DBSession` (`Depends(get_db)`), `CurrentUser` (`get_current_user`), `OptionalUser` (`get_optional_user`), `oauth2_scheme` (`tokenUrl="/api/v1/login"`).
  - `is_valid_rag_service_request(request)` - `X-RAG-Service-Token` check via `hmac.compare_digest`; false when the configured token is empty.
  - `get_user_id_value(user)`, `resolve_rag_user_id(*, request_user_id, user, is_service_request)`, `resolve_owned_session_id(db, *, session_id, user_id)`.

## Invariants
- `get_current_user` requires a valid, non-blacklisted ACCESS token for an existing, active User at the current `token_version`, else 401 [deps.py:get_current_user, core/security.py:load_authorized_user].
- `get_optional_user`: no `Authorization` header gives `None`; a malformed header or an invalid/expired/revoked token raises 401, never silently anonymous [deps.py:get_optional_user].
- `resolve_rag_user_id`: service-token callers use the supplied id, else the JWT id; JWT callers whose body `user_id` differs get 403; anonymous callers supplying a `user_id` get 403; anonymous with none returns `None` (callers decide 401). `None`, `""` and `"anonymous"` count as not supplied. No User is loaded for service-token callers, so anyone holding that token can still act for a Deactivated User [deps.py:resolve_rag_user_id].
- `resolve_owned_session_id`: `None` passes through; a missing Chat Session is 404 and another User's is 403 [deps.py:resolve_owned_session_id].

## Side Effects
- `get_current_user` reads the DB (token blacklist, user lookup) [deps.py].
- `DBSession` commits on success and rolls back on exception (see `get_db` in [core](../core/README.md)).

## Verification
- Run: `uv run pytest`
