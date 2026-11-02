# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Package manager is `uv`. Python 3.11–3.12 for the backend (`requires-python = ">=3.11,<3.13"`). Voice worker is `>=3.11,<3.12`.

```bash
# Backend
uv sync                                    # install main deps
uv sync --extra dev                        # + pytest, ruff, ragas
uv run uvicorn app.main:app --reload

# Tests
uv run pytest                              # asyncio_mode=auto, testpaths=["tests"]
uv run pytest tests/test_api/test_rag.py::test_rag_query_direct_path   # single test
uv run pytest tests/test_eval/             # RAGAS eval (needs OPENAI_API_KEY)
uv run python scripts/run_ragas_eval.py    # RAGAS against a *running* backend
uv run python scripts/run_retrieval_eval.py --k 3

# Lint (ruff: line-length 120, select E/F/I/UP)
uv run ruff check .
uv run ruff format .

# Migrations
uv run alembic revision --autogenerate -m "..."
uv run alembic upgrade head

# Voice worker — SEPARATE project, separate venv
cd agents/voice && uv sync && uv run python src/agent.py dev
cd agents/voice && uv run pytest

# Docker (only the `dev` and `voice-dev` profiles are active; prod services are commented out)
docker compose --profile dev --profile voice-dev up -d --build

# Gradio test harness
uv sync --extra demo && uv run python demo/gradio_app.py
```

Many tests under `tests/test_api/` build an `ASGITransport(app=app)` and therefore import the real app — they need PostgreSQL reachable. They mock crews/LLM/embeddings via `monkeypatch.setattr` on the *module path* (`"app.services.llm_provider.classify_intent"`), not on the importing module, because `app/api/v1/rag.py` imports those functions lazily inside the handler.

## Two isolated Python projects

`crewai` and `livekit-agents` pin conflicting `opentelemetry-sdk` versions. The voice worker is therefore a **standalone uv project** at `agents/voice/` with its own `pyproject.toml`/`uv.lock`, and it never imports `app.*`. It reaches the backend purely over HTTP (`agents/voice/src/rag_service.py` → `POST /api/v1/context/prefetch` and `/api/v1/rag/query`), authenticating with the `X-RAG-Service-Token` header.

Prefetch is Context Prefetch (Message similarity only) — suggestive, not a Grounded Answer. Grounded Answers come from `/rag/query`.

Never add `livekit-agents` to the root `pyproject.toml`. The root only carries `livekit`/`livekit-api` for token minting.

## Request flow — `POST /api/v1/rag/query`

HTTP adapter: `app/api/v1/rag.py`. Knowledge-path orchestration: `app/services/rag_service.py`. Retrieval: `app/services/retrieval/` (`run_retrieval`).

Ordered path:

1. `resolve_rag_user_id()` (`app/api/deps.py`) — authoritative User scope (fail closed).
2. `check_rate_limit()` — in-process sliding window (`app/core/rate_limit.py`). Redis is not used.
3. `normalize_for_cache_key()` / `normalize_for_retrieval()` (`app/services/query_normalizer.py`).
4. `classify_intent()` — keyword heuristic first, LLM fallback. Fails **open** to Knowledge Query.
5. Direct Chat → `direct_chat` / `stream_direct_chat` → `routed_to="direct"`, `grounded=False`.
6. Semantic Answer Cache lookup (`get_cached_response`, Corpus Epoch + version + TTL + similarity gates) → `routed_to="cache"`, `grounded=True`.
7. Knowledge Query → `answer_knowledge_query()` → `run_retrieval()` then one synthesis call (SupportCrew by default, or direct synthesis if `SYNTHESIS_BACKEND=direct`) → `routed_to="crewai"` when the crew path answers.
8. Citation validation (`app/services/grounding.py`) sets `grounded`. Only grounded crew answers are cacheable (`should_cache`).
9. Failures / empty-looking synthesis degrade to Direct Chat → `routed_to="direct_fallback"`, `outcome="degraded"` (never a 500).
10. `BackgroundTasks`: optional `populate_semantic_cache`, `persist_trace`, and MemoryCrew (substance-gated).

Observability contract — preserve these `routed_to` values: `cache` | `direct` | `crewai` | `direct_fallback` | `harness` (set only when the Adaptive Agent Harness loop ran). Response also carries `outcome`, `grounded`, `trace_id`, and `citations`.

## Auth scoping rules (`resolve_rag_user_id`)

Three caller classes, deliberately asymmetric:
- **JWT user** — identity wins. A `user_id` in the body that disagrees with the token → 403.
- **Internal service token** (`X-RAG-Service-Token`, compared with `hmac.compare_digest`) — may supply any `user_id`.
- **Anonymous** — supplying a `user_id` → 403; **no `user_id` at all → 401**. `/rag/query` has no unscoped mode. Every store it reads is User-owned. Enforced by `test_rag_query_anonymous_is_rejected` (no crew, no classifier, no embedding call).

The service-token path loads no User, so it can still act for a Deactivated User. That is the accepted limit of a trusted caller.

## Token rules (`load_authorized_user`)

`get_current_user` and `/refresh` share one check: the User must exist, be active, and match the token's `tv` claim. Keep every token-based path on it.

- `users.token_version` revokes all of a User's tokens; the blacklist revokes one. A password change adds one to the version. A token with no `tv` claim counts as version 0.
- Tokens carry `username`, so `username` must stay unchangeable: a freed name could otherwise inherit older tokens.
- Deactivation has no API. Set `is_active = false` directly. To reactivate, set it back and add one to `token_version` in the same statement, or older tokens work again: `UPDATE users SET is_active = true, token_version = token_version + 1 WHERE id = '<user id>';`
- Run `uv run alembic upgrade head` before deploying. `create_all` does not add columns to existing tables, and a missing `token_version` fails every login while `/health/ready` still passes.

## Embeddings are dimension-coupled

`settings.EMBEDDING_DIMENSIONS` is load-bearing in places that must stay in sync:
- `Message.embedding` — `Vector(settings.EMBEDDING_DIMENSIONS)` + `ix_messages_embedding_hnsw`.
- `Chunk.embedding` — same dimension + `ix_chunks_embedding_hnsw`.
- The Neo4j `semantic_cache_index` vector index — `init_semantic_cache()` detects a dimension change at startup and **drops + recreates** the index.
- `_validate_embedding_dimensions()` raises if a provider returns a different width.

Switching provider (`openai` 1536 ↔ `huggingface`/MiniLM 384) requires an Alembic migration re-typing columns and re-embedding existing rows.

`app/services/embeddings.py` is the single source of truth — semantic cache, pgvector search, retrieval, and context prefetch all go through it. Do not construct OpenAI/SentenceTransformer clients elsewhere. Use `embed_text()` from sync/CrewAI threads, `embed_text_async()` from endpoints, `embed_text_async_safe()` for best-effort paths.

## Async/sync boundaries

- **CrewAI tools** that remain (`agents/crews/tools/`, currently `MemoryStoreTool`) run `_run()` synchronously in worker threads that may already own an event loop. Always use `run_async()` from `agents/crews/tools/async_bridge.py` — never `asyncio.run()`.
- **Crew kickoff from FastAPI** must be wrapped in `asyncio.to_thread` — `Crew.kickoff()` is blocking.
- **Mem0 SDK** methods are blocking; wrap in `asyncio.to_thread` from async callers.

## Lazy, thread-safe singletons

The Neo4j driver (`app/services/graph_search.py`), the SentenceTransformer encoder (`app/services/embeddings.py`), and the Mem0 client (`app/memory/mem0_service.py`) all use double-checked locking and initialize on first use, **not** at import. `tests/test_agents/test_crew_config_split.py::test_graph_search_import_does_not_connect` enforces this so unit tests run without Neo4j. Preserve the pattern when adding external clients.

## Configuration

`app/core/config.py` composes single-concern `BaseSettings` classes into one `Settings` via multiple inheritance, exported as the module-level `settings` singleton. Lifespan (`app/core/setup.py`) boots telemetry, optional `create_all`, semantic cache index init, and the local embedding model — it does **not** dispatch on `isinstance(settings, …)` mixins.

Secrets are `SecretStr` — always `.get_secret_value()`.

## Storage layout

- **PostgreSQL** — relational tables, Corpus (`Document` / `Chunk`), Messages, retrieval traces, conversation records. `Message.embedding` and `Chunk.embedding` are pgvector (HNSW/cosine). Managed by Alembic; `alembic/env.py` auto-imports every module under `app.models`.
- **Neo4j** — Knowledge Graph *and* Semantic Answer Cache (`:SemanticCache` nodes, User-scoped).
- **Mem0** — owns its own pgvector collection (`mem0_memories`) and Neo4j graph store. Alembic must not manage Mem0 tables.
- **Redis** — not used by the app. Compose / `.env.example` may still mention it; rate limiting is in-process.

Note `create_tables_on_start=True` in `app/main.py` coexists with Alembic; `Base.metadata.create_all` runs on every startup.

### Semantic Answer Cache contract

An entry is **servable** only when all of these hold (`app/services/semantic_cache.py`):
1. `corpus_epoch` matches the tenant's current Corpus Epoch.
2. `cache_version` matches the fingerprint of embedding model + LLM model + synthesis prompt.
3. `timestamp` is within `SEMANTIC_CACHE_TTL_SECONDS`.
4. Vector similarity clears the provider floor (defaults: openai `0.97`, huggingface `0.985`) or `SEMANTIC_CACHE_SCORE_THRESHOLD` if set.

**Write gate** (`should_cache`): `grounded` ∧ `routed_to=="crewai"` ∧ trace has context ∧ no arm error in the trace. Do not cache Degraded Answers or Direct Chat.

## CrewAI crews

Two `@CrewBase` crews under `agents/crews/`, both `Process.sequential`:
- **SupportCrew** — single tool-less `answer_synthesizer`; `memory=False`; 30 s cap. Kickoff inputs: `{"query", "context"}` where `context` was built by `run_retrieval` / `build_context_block`. Retrieval tools (Vector/Graph/MemorySearch) were removed — do not reintroduce them on the synthesizer.
- **MemoryCrew** — `entity_extractor` → `graph_updater` (`MemoryStoreTool`); `memory=True`; 60 s cap; fire-and-forget background task.

`answer_synthesizer` deliberately holds no tools: it reads retrieved content, which is attacker-influenceable. Pairing it with a retrieval tool reopens a stored-injection → exfiltration loop.

### Tenant scope is a constructor argument, never a prompt or tool argument

Both crews take `user_id` in `__init__`. Tools that still exist declare `user_id` as a **pydantic field on the tool, absent from `args_schema`**, so the LLM cannot override it. Do not reintroduce `user_id` into any `args_schema` or crew `kickoff` inputs. `tests/test_agents/test_tool_tenant_scoping.py` enforces this.

Correspondingly, retrieval functions **require** `user_id` and raise `ValueError` without it — the filter is not optional.

Note: `@CrewBase` applies a metaclass that *rebuilds* the class, so a zero-arg `super().__init__()` in a crew `__init__` raises `TypeError`. Omit it; `CrewBaseMeta.__call__` runs its own initialization after your `__init__` returns.

Agent/task prompts live in per-crew YAML (`config/support_agents.yaml`, `config/support_tasks.yaml`, and the `memory_*` pair). The split is enforced by tests: each crew's tasks may only reference its own agents. Add prompt changes to YAML, not Python.

`build_crewai_llm()` / `get_async_llm_client()` in `app/services/llm_provider.py` abstract three providers (`openai` | `google` | `openrouter`) behind the OpenAI-compatible API; each has provider-specific model-name prefixing rules (`gemini/`, `openrouter/`). Route all LLM access through these builders.

## Agent skills

### Issue tracker

Issues and specs are tracked in this repository's GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The repository uses the canonical engineering-skill triage labels. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repository; domain docs live at the repository root. See `docs/agents/domain.md` and `CONTEXT.md`.

## Skills

`.agents/skills/` holds vendored third-party skills pinned by `skills-lock.json` (postgres, rag-implementation, crewai-multi-agent, livekit-agents, pydantic, fastapi-pro, …). Treat them as read-only reference material — edits are overwritten on re-sync.
