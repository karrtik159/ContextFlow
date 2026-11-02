# corpus

## Overview
The corpus lifecycle package. It holds the write path for `Document` and `Chunk` rows (ingest, list, replace, delete) and the change event that bumps the tenant's corpus epoch [corpus/__init__.py]. The store does not call `corpus_changed` itself. The API layer owns the transaction and calls it [corpus/store.py module docstring].

## Interface
- Re-exports from `corpus/events.py`: `corpus_changed`, `get_corpus_epoch`, `get_corpus_epoch_safe` [corpus/__init__.py].
  - `bump_corpus_epoch(db, *, user_id)` is defined in `events.py` but is not re-exported. It does an upsert on `UserCorpusState` and returns the new epoch [corpus/events.py:bump_corpus_epoch].
- Re-exports from `corpus/store.py`: `IngestResult`, `compute_checksum`, `ingest_document`, `list_documents`, `delete_document`, `replace_document` [corpus/__init__.py].
  - `IngestResult` is a frozen dataclass with `document_id`, `chunk_count`, `token_count`, `was_deduplicated`, `hard_split_chunks` [corpus/store.py:IngestResult].
  - `get_document` exists in `store.py` but is not re-exported [corpus/store.py:get_document].
- Depends on `app/services/chunkers` ([../chunkers/README.md](../chunkers/README.md)) through `resolve_chunker` [corpus/store.py:ingest_document].

## Invariants
- `user_id` is required on every store function. A falsy value raises `ValueError` [corpus/store.py:_require_user_id].
- `Chunk.user_id` is written on every chunk row [corpus/store.py:ingest_document].
- Ingest is idempotent on `(user_id, checksum)`, where the checksum is a SHA-256 of the text. A repeat returns the existing document with `was_deduplicated=True` [corpus/store.py:ingest_document, compute_checksum].
- Ingest raises `ValueError` on blank text, on zero chunks, and on any chunk over `settings.EMBEDDING_MAX_TOKENS` [corpus/store.py:ingest_document].
- Embeddings are produced in one batched call, and the vector count must equal the chunk count [corpus/store.py:ingest_document].
- `delete_document` and `replace_document` treat another tenant's id the same as a missing id. They return `False` and `None` respectively [corpus/store.py:delete_document, replace_document].
- `replace_document` deletes and flushes the old document before re-ingesting, so identical content builds a fresh document. If the new text matches another existing document, dedup wins [corpus/store.py:replace_document].
- `get_corpus_epoch` returns 0 for a tenant with no mutations [corpus/events.py:get_corpus_epoch].
- `get_corpus_epoch_safe` never raises. It reads a non-UUID scope as epoch 0, runs the query in a SAVEPOINT, and degrades to 0 on error [corpus/events.py:get_corpus_epoch_safe].
- The epoch bump is transactional with the caller's session. Cache invalidation in Neo4j is best-effort, and failures are logged rather than raised [corpus/events.py:corpus_changed].

## Side Effects
- PostgreSQL writes through `db.add`, `db.add_all`, `db.delete` and `db.flush`. These touch `Document`, `Chunk` and `UserCorpusState` [corpus/store.py, corpus/events.py:bump_corpus_epoch].
- Calls the embedding service `embed_texts_async` [corpus/store.py:ingest_document].
- `corpus_changed` lazily imports and calls `semantic_cache.invalidate_user_cache`, which deletes the tenant's Neo4j cache entries [corpus/events.py:corpus_changed].
- Logs a warning when chunks were hard-split [corpus/store.py:ingest_document].

## Verification
- Run: `uv run pytest`
