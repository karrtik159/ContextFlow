# demo

## Overview
Gradio development test harness (`gradio_app.py`) that talks to a running backend over HTTP using `urllib`. Needs the `demo` extra.

## Interface
- Env: `API_BASE_URL` (default `http://127.0.0.1:8000`), `GRADIO_DEMO_USER_ID` (default `demo-user`), `GRADIO_DEMO_ROOM` (default `atlas-room`).
- `_request_json(method, path, payload)` - returns `{"ok", "status_code", "data"|"error"}`; 45 s timeout; HTTP/URL errors are returned, not raised.
- `send_rag_message` -> `POST /api/v1/rag/query`; `add_memory` -> `POST /api/v1/memories/add`; `search_memory` -> `POST /api/v1/memories/search`; `list_memories` -> `GET /api/v1/memories/{user_id}`; `create_livekit_token` -> `POST /api/v1/livekit/token`; `clear_chat`.
- Launch (`__main__`): `demo.queue().launch` on `127.0.0.1:7860`.

## Invariants
- Does not import `app.*`; backend access is HTTP only.
- `_request_json` sends only `Accept` / `Content-Type` headers (no auth header), so backend auth rules apply as for an unauthenticated caller.

## Side Effects
- Network calls to the backend; opens a local web server on port 7860.

## Verification
- Run: `uv sync --extra demo && uv run python demo/gradio_app.py`
