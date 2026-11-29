# app/models

## Overview
SQLAlchemy ORM models (declarative `Base` from `app.core.db`) for PostgreSQL. `__init__.py` imports every model so metadata is registered.

## Interface

| Class | `__tablename__` | Notes |
|---|---|---|
| `User` (`user.py`) | `users` | unique `email`, `username`; `is_active`; `token_version` (integer, default 0); `sessions` relationship |
| `ChatSession` (`chat_session.py`) | `chat_sessions` | FK `users.id` CASCADE |
| `Message` (`message.py`) | `messages` | `embedding` `Vector(settings.EMBEDDING_DIMENSIONS)`, nullable; index `ix_messages_embedding_hnsw` (HNSW, `vector_cosine_ops`, m=16, ef_construction=64); `ix_messages_user_id` |
| `Document` (`document.py`) | `documents` | unique `uq_documents_user_checksum` (`user_id`, `checksum`); status enum `document_status` |
| `Chunk` (`document.py`) | `chunks` | `embedding` `Vector(settings.EMBEDDING_DIMENSIONS)`, nullable; `ix_chunks_embedding_hnsw` (HNSW, cosine, m=16, ef_construction=64); `ix_chunks_content_tsv` (GIN); `ix_chunks_user_document`; `uq_chunks_document_index` |
| `UserCorpusState` (`corpus_state.py`) | `user_corpus_state` | PK `user_id` (FK `users.id` CASCADE), integer `epoch` |
| `RetrievalTraceRecord` (`retrieval_trace.py`) | `retrieval_traces` | JSONB `stages`, `ARRAY(UUID)` `final_chunk_ids`; `ix_retrieval_traces_user_created` |
| `ConversationRun` (`conversation_record.py`) | `conversation_runs` | `ix_conversation_runs_user_created`, `ix_conversation_runs_session_created` |
| `ModelUsageEvent` (`conversation_record.py`) | `model_usage_events` | FK `conversation_runs.id` CASCADE; `ix_model_usage_events_run`, `ix_model_usage_events_model_created` |
| `TokenBlacklist` (`token_blacklist.py`) | `token_blacklist` | unique indexed `token` |

Also: enum `message_role` (`user`/`assistant`/`system`) on `Message.role`; `DocumentStatus` enum values `pending`/`processing`/`completed`/`failed`; `Chunk.content_tsv` is a persisted computed `to_tsvector('english', text)`.

## Invariants
- `Message.embedding` and `Chunk.embedding` dimension is `settings.EMBEDDING_DIMENSIONS`; changing it needs a migration re-typing columns.
- `Chunk.user_id` and `Message.user_id` are deliberately denormalized, NOT NULL tenant columns (code comments: HNSW scan applies WHERE after its global candidate walk); queries must filter on them.
- `Document` uniqueness is per user (`user_id`, `checksum`), so re-ingest is idempotent per tenant.
- `Chunk` carries `chunker_version` (default 1), `was_hard_split`, `char_start`/`char_end` indexing `Document.raw_text`.
- `UserCorpusState.epoch` is monotonic; absent row means epoch 0 (comment in `corpus_state.py`).
- `RetrievalTraceRecord.user_id` and `ConversationRun.user_id` are `String(64)` with no FK, so records outlive the user; `ConversationRun.session_id` is `SET NULL` on session delete.
- Deleting a `User` cascades to sessions; sessions cascade to messages; documents cascade to chunks.
- `User.token_version` is copied into each token; adding one rejects every token issued before.
- Mem0 tables (`mem0_memories`) are not defined here.

## Side Effects
- Importing `document.py` / `message.py` reads `settings.EMBEDDING_DIMENSIONS` from `app.core.config` at import time.
- Defining the models registers tables on `Base.metadata` (used by Alembic autogenerate and startup `create_all`).

## Verification
- Run: `uv run pytest tests/test_models/`
