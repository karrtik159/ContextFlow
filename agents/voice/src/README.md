# agents/voice/src

## Overview
LiveKit voice worker sources. Does not import `app.*`; talks to the backend over HTTP only [rag_service.py:_post_json].

## Interface
- `server`, `voice_session` (agent name `atlas-voice-agent`), `SessionInfo`, `_extract_chat_session_id`, `_get_noise_cancellation` [agent.py]. Entry: `cli.run_app(server)`.
- `RouterAgent` with tool `transfer_to_rag` [router_agent.py:RouterAgent].
- `RAGAgent` with `on_enter`, `on_user_turn_completed` (prefetch and inject), tools `search_knowledge` and `transfer_to_router` [rag_agent.py:RAGAgent].
- HTTP helpers [rag_service.py]: `get_session_user_id`, `get_chat_session_id`, `inject_prefetched_context`, `prefetch_context` (POST `/api/v1/context/prefetch`, 10 s timeout), `search_knowledge_base` (POST `/api/v1/rag/query`, 30 s timeout).

## Invariants
- `X-RAG-Service-Token` header is sent only when `RAG_SERVICE_TOKEN` is non-empty [rag_service.py:_post_json].
- `user_id` defaults to `"anonymous"` when missing [rag_service.py:get_session_user_id, agent.py:SessionInfo].
- `prefetch_context` swallows errors and returns `None`; `search_knowledge_base` returns error strings instead of raising [rag_service.py].
- Base URL from `API_BASE_URL`, default `http://app-dev:8000` [rag_service.py:API_BASE_URL].
- Endpoint paths are module constants [rag_service.py]: `CONTEXT_PREFETCH_PATH = "/api/v1/context/prefetch"` (used by `prefetch_context`) and `RAG_QUERY_PATH = "/api/v1/rag/query"` (used by `search_knowledge_base`); both are passed as `path=` to `_post_json`.

## Side Effects
- Loads `.env.local` and `.env` at import [agent.py:load_dotenv].
- Connects to LiveKit, loads Silero VAD, configures STT/LLM/TTS model strings [agent.py:voice_session].
- Outbound HTTP via httpx; adds a system message to the chat context [rag_service.py:inject_prefetched_context].

## Verification
- Run: `cd agents/voice && uv run pytest`
