# services

## Overview
The service layer for the RAG backend. It covers query normalization, embeddings, LLM provider access, the semantic answer cache, orchestration of the Knowledge Query path, grounding checks, usage accounting, and persistence helpers. Four subpackages hold the larger concerns: chunking strategies, the corpus lifecycle, the agent harness, and the retrieval pipeline. HTTP routing lives in `app/api/v1/rag.py`, not here.

## Interface
Subpackages:
- [chunkers](./chunkers/README.md): content-type to chunker registry (`register_chunker`, `resolve_chunker`).
- [corpus](./corpus/README.md): document ingest, replace and delete, plus corpus epoch bumping (`ingest_document`, `corpus_changed`).
- [harness](./harness/README.md): budgeted adaptive loop over Skills (`run_harness`, `try_harness_before_retrieve`).
- [retrieval](./retrieval/README.md): Evidence Engine (`run_retrieval`, `build_context_block`, RRF).

Modules in this directory:
- `rag_service.py`:
  - `RagOutcome`
  - `should_cache`
  - `answer_knowledge_query`
  - `complete_knowledge_answer`
  - `_synthesize` (the SupportCrew call)
  - `NO_CONTEXT_ANSWER`
  - `MIN_PLAUSIBLE_ANSWER_CHARS` (= 5)
  - `SYNTHESIS_SYSTEM_PROMPT`
- `synthesis.py`: `synthesize` dispatches on `settings.SYNTHESIS_BACKEND` (`crewai` or `direct`).
- `grounding.py`: `validate_citations` returns a `CitationCheck`.
- `embeddings.py`:
  - `embed_text`, `embed_text_async`, `embed_texts`, `embed_texts_async`, `embed_text_async_safe`
  - `count_tokens`, `head_within_token_budget`
  - `init_local_embedding_model`
- `llm_provider.py`:
  - `build_crewai_llm`, `build_crewai_embedder`
  - `get_async_llm_client`, `get_openai_compatible_kwargs`
  - `classify_intent`, `direct_chat`, `stream_direct_chat`
- `semantic_cache.py`:
  - `cache_version`
  - `init_semantic_cache`
  - `get_cached_response`
  - `populate_semantic_cache`
  - `invalidate_user_cache`
- `query_normalizer.py`: `normalize_for_retrieval`, `normalize_for_cache_key`, `PII_REGEX_PATTERNS`.
- `reranker.py`: `rerank_sync`, `rerank_async`, `warm_up`, `RerankUnavailable`, `reset_reranker_for_tests`.
- `graph_search.py`: `get_driver`, `find_related_entities`, `close_driver`.
- `usage.py`: `ModelUsage`, `collect_model_usage`, `record_response_usage`, `record_embedding_usage`, `record_usage`.
- `conversation_records.py`: `ConversationConclusion`, `UsageSummary`, `persist_conversation`, `append_usage`, `get_usage_summary`.
- `trace_store.py`: `persist_trace`.
- `vector_search.py`: `search_similar_messages`.
- `crud.py`: FastCRUD instances `user_crud`, `session_crud`, `message_crud`, `token_blacklist_crud`.
- `chunking.py`: `chunk_document`, `ChunkDraft`, `CHUNKER_VERSION`.
- `ingestion.py`: re-export shim for `IngestResult`, `compute_checksum`, `ingest_document`. It contains no logic.

## Invariants
- `RagOutcome.routed_to` values are `cache | direct | crewai | direct_fallback | harness`. `harness` is set only when the harness loop ran [rag_service.py module docstring; harness/loop.py:run_harness].
- `should_cache` requires `grounded`, `routed_to == "crewai"`, a trace with context, and no stage whose metadata carries an `error` [rag_service.py:should_cache].
- The knowledge path abstains with `NO_CONTEXT_ANSWER` when there is no context, unless `HARNESS_ENABLED` routes it to the `retry-on-insufficient` skill [rag_service.py:answer_knowledge_query].
- Synthesis output shorter than `MIN_PLAUSIBLE_ANSWER_CHARS` (5 characters after `strip()`) is treated as a failure and degrades to `direct_chat` with `routed_to="direct_fallback"` and `outcome="degraded"`. The same check is re-applied after citation repair [rag_service.py:complete_knowledge_answer, MIN_PLAUSIBLE_ANSWER_CHARS].
- `synthesize` raises `ValueError` on an unknown `SYNTHESIS_BACKEND` [synthesis.py:synthesize].
- `_synthesize` runs the crew with `SupportCrew(user_id=user_id)` inside `asyncio.to_thread`. The kickoff inputs are `query` and `context` only [rag_service.py:_synthesize].
- `validate_citations` resolves `[n]` labels against the supplied chunks' `citation_label`s. Unresolvable labels mark the answer ungrounded [grounding.py:validate_citations, CitationCheck].
- A cache entry is servable only if `corpus_epoch`, `cache_version` and the `timestamp` TTL all match [semantic_cache.py:get_cached_response, cache_version, _min_valid_timestamp_ms].
- `cache_version` is derived from `EMBEDDING_MODEL`, `LLM_MODEL` and the synthesis prompt [semantic_cache.py:cache_version].
- The embedding service is the single entry point for vector generation [embeddings.py module docstring]. `embed_text_async_safe` returns `None` on failure [embeddings.py:embed_text_async_safe].
- The Neo4j driver is created lazily, behind a lock, not at import [graph_search.py:_get_driver, _driver_lock].
- The cross-encoder is loaded lazily and failure raises `RerankUnavailable` [reranker.py:_get_cross_encoder, rerank_sync].
- `trace_store.persist_trace` is best-effort: it owns its own session and swallows failures [trace_store.py module docstring].
- `persist_conversation` and `append_usage` catch and log exceptions [conversation_records.py].
- `ingestion.py` is a re-export shim. New code imports from `app.services.corpus` [ingestion.py module docstring].

## Side Effects
- PostgreSQL writes: traces (`trace_store`), conversation runs and usage events (`conversation_records`), and corpus rows (`corpus`).
- Neo4j: `:SemanticCache` reads and writes, and `init_semantic_cache` creates the vector index [semantic_cache.py]. Graph queries run in `graph_search`.
- Network calls to the configured LLM and embedding providers (`llm_provider`, `embeddings`).
- Local model loads: SentenceTransformer (`embeddings.init_local_embedding_model`) and the cross-encoder (`reranker`).
- Per-request usage is captured in a `ContextVar` [usage.py:_usage_events].
- Crew kickoff in a worker thread [rag_service.py:_synthesize].

## Verification
- Run: `uv run pytest` (see `tests/test_services` and `tests/test_api`)
