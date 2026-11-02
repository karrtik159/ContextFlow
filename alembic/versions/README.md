# alembic/versions

## Overview
Alembic revision scripts for the PostgreSQL schema. Each file declares `revision`, `down_revision`, `upgrade()`, `downgrade()`.

## Interface
Revision chain, oldest first (verified from `revision` / `down_revision` in each file):

| Revision (file) | down_revision | Purpose (from `upgrade()`) |
|---|---|---|
| `e919e25496eb` (`e919e25496eb_initial_schema.py`) | None | Initial schema: `users`, `chat_sessions`, `messages` (+ indexes) |
| `ae3dda9301bb` (`ae3dda9301bb_add_hnsw_index_to_messages.py`) | `e919e25496eb` | HNSW index `ix_messages_embedding_hnsw` (m=16, ef_construction=64, cosine) |
| `76b266f284a0` (`76b266f284a0_vector_model_updated_using_openasource_.py`) | `ae3dda9301bb` | Alter `messages.embedding` VECTOR 1536 -> 384 |
| `8ad35117ed9d` (`8ad35117ed9d_add_token_blacklist.py`) | `76b266f284a0` | Create `token_blacklist` table + unique token index |
| `249a56ed13b9` (`249a56ed13b9_check.py`) | `8ad35117ed9d` | No-op ("check"): docstring says Mem0-owned pgvector tables are not managed by Alembic |
| `d4e9f0a1b2c3` (`d4e9f0a1b2c3_restore_message_embedding_dimension.py`) | `249a56ed13b9` | Restore `messages.embedding` dimension (nulls embeddings, alters column, recreates index) |
| `f1a2b3c4d5e6` (`f1a2b3c4d5e6_add_documents_and_chunks.py`) | `d4e9f0a1b2c3` | Create `documents` and `chunks` (+ user/document indexes, vector index) |
| `a7b8c9d0e1f2` (`a7b8c9d0e1f2_add_retrieval_traces.py`) | `f1a2b3c4d5e6` | Create `retrieval_traces` |
| `b8c9d0e1f2a3` (`b8c9d0e1f2a3_add_corpus_lifecycle.py`) | `a7b8c9d0e1f2` | Add `documents.raw_text`; create `user_corpus_state` |
| `c9d0e1f2a3b4` (`c9d0e1f2a3b4_add_chunk_provenance.py`) | `b8c9d0e1f2a3` | Add `chunks.chunker_version`, `chunks.was_hard_split` |
| `d0e1f2a3b4c5` (`d0e1f2a3b4c5_message_arm_parity.py`) | `c9d0e1f2a3b4` | Messages: add `user_id` (backfilled, NOT NULL, indexed `ix_messages_user_id`) and `embedding_truncated` |
| `e1f2a3b4c5d6` (`e1f2a3b4c5d6_add_conversation_usage_ledger.py`) | `d0e1f2a3b4c5` | Create `conversation_runs` and `model_usage_events` (+ indexes) |
| `4c1e7b9a2d3f` (`4c1e7b9a2d3f_add_user_token_version.py`) | `e1f2a3b4c5d6` | Add `users.token_version` (NOT NULL, default 0). Required before deploying this code: without it every login fails, while `/health/ready` still passes, because `create_all` does not add columns to existing tables |

`d4e9f0a1b2c3_restore_message_embedding_dimension.py` defines module constant `TARGET_DIMENSIONS = settings.EMBEDDING_DIMENSIONS`, read at import time. When it equals 384, both `upgrade()` and `downgrade()` return immediately (no-op). Otherwise `upgrade()` alters `messages.embedding` from `VECTOR(384)` to `VECTOR(TARGET_DIMENSIONS)` and `downgrade()` reverses that; both drop and recreate `ix_messages_embedding_hnsw` and null existing embeddings.

## Invariants
- The chain is linear with a single root (`e919e25496eb`, `down_revision = None`) and a single head (check with `uv run alembic heads`). A new revision must set `down_revision` to the current head.
- Mem0 tables are not managed here (see `249a56ed13b9` docstring).
- Embedding column dimensions must match `settings.EMBEDDING_DIMENSIONS` (see `76b266f284a0`, `d4e9f0a1b2c3`).

## Side Effects
- `upgrade()` mutates the PostgreSQL schema; `d4e9f0a1b2c3` and `d0e1f2a3b4c5` also run `op.execute` data statements (embedding nulling, `user_id` backfill).

## Verification
- Run: `uv run alembic upgrade head` (check heads with `uv run alembic heads`)
