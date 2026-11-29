# app/memory

## Overview
Mem0 integration layer for long-term user memories. `mem0_service.py` wraps the Mem0 `Memory` client as a lazily created, thread-safe singleton configured for pgvector and Neo4j.

## Interface
- `Mem0Service` (classmethods): `get_client()`, `add_memory(content, user_id, metadata=None)`, `search_memories(query, user_id, limit=5)`, `get_all_memories(user_id)`.
- `clean_memory_content(content) -> str | None`.

## Invariants
- Client is created on first `get_client()` call with double-checked locking (`Mem0Service._lock`), not at import.
- Mem0 owns its own pgvector collection `mem0_memories` and a Neo4j graph store; Alembic must not manage these tables (module docstring).
- `clean_memory_content` returns `None` for known low-signal values (`_LOW_SIGNAL_MEMORY_VALUES`) or text shorter than 8 characters; `add_memory` then returns `{"skipped": True, "reason": "low_signal_memory"}`.
- `search_memories` returns `[]` for a blank query.
- Every operation takes a `user_id` and passes it to Mem0.
- Embedder follows `settings.EMBEDDING_PROVIDER` (`huggingface` or OpenAI default); the LLM config is always provider `openai`.
- Mem0 SDK calls are blocking; async callers must wrap them in `asyncio.to_thread()`.

## Side Effects
- First `get_client()` runs `Memory.from_config`, connecting to PostgreSQL (`settings.POSTGRES_SYNC_PREFIX` + `POSTGRES_URI`) and Neo4j (`NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD`), and logs at INFO.
- `add_memory` writes to Mem0 storage (LLM and embedding calls happen inside Mem0).
- Reads secrets via `.get_secret_value()` from `settings`.

## Verification
- Run: `uv run pytest`
