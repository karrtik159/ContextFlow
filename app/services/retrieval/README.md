# retrieval

## Overview
The Evidence Engine, a deterministic retrieval pipeline. `run_retrieval` rewrites the query, fans out to the registered arms, fuses the results with Reciprocal Rank Fusion, optionally reranks, applies a threshold, and optionally assesses sufficiency. It makes no LLM call by default. HyDE and multi-query rewriting are flag-gated [retrieval/pipeline.py:run_retrieval; retrieval/rewrite.py:rewrite_query]. Every stage appends a `StageRecord` to the `RetrievalTrace` [retrieval/contracts.py].

## Interface
- Re-exported by the package [retrieval/__init__.py:__all__]:
  - `RetrievalTrace`, `RetrievedChunk`, `SourceName`, `StageRecord`
  - `FusedChunk`, `DEFAULT_RRF_K`, `reciprocal_rank_fusion`, `assign_citation_labels`
  - `run_retrieval`, `build_context_block`
  - `rerank_fused`
  - `RewrittenQuery`, `build_sparse_query`, `deterministic_rewrite`, `extract_identifiers`, `rewrite_query`
- `run_retrieval(db, *, user_id, original_query, retrieval_query, query_embedding, top_k=None) -> RetrievalTrace` [retrieval/pipeline.py].
- `build_context_block(...)` renders the final chunks within `settings.CONTEXT_TOKEN_BUDGET` [retrieval/pipeline.py:build_context_block].
- `SourceName` is `Literal["vector","bm25","messages","graph","memory"]` [retrieval/contracts.py].
- `ARM_REGISTRY` is a tuple of `ArmSpec` with these weights [retrieval/arms.py]:

  | Arm | Kind | Weight | Function |
  |---|---|---|---|
  | `vector` | db | 1.0 | `search_chunks` |
  | `messages` | db | 0.4 | `search_messages` |
  | `bm25` | db | 1.0 | `search_chunks_sparse` |
  | `graph` | external | 0.6 | `search_graph` |
  | `memory` | external | 0.5 | `search_memory` |

  `bm25` is gated by `settings.SPARSE_ENABLED`. `ArmContext` and `source_weights()` are defined alongside.
- Source arms in `retrieval/sources.py`:
  - `search_chunks`, `search_chunks_sparse`, `find_uncovered_terms`, `search_messages`, `search_graph`, `search_memory`
  - `extract_entity_candidates`
  - `HNSW_EF_SEARCH = 200`
- `assess_sufficiency`, `salient_terms` and `SufficiencyVerdict` [retrieval/sufficiency.py].
- The `rerank_fused` signature [retrieval/rerank.py]:

  ```python
  async def rerank_fused(
      query: str,
      fused: list[FusedChunk],
      *,
      candidates: int,
      min_score: float = 0.0,
  ) -> tuple[list[FusedChunk], dict[str, Any]]
  ```

  It returns `(ordering, metadata)`. `metadata` always records whether the rerank ran and why not, for example `{"ran": False, "reason": "no candidates"}` on empty input. Only the first `candidates` items are rescored; the tail keeps its fused order after them.
- `SOURCE_WEIGHTS = source_weights()` is a module-level dict in `retrieval/pipeline.py`, derived from `ARM_REGISTRY` [retrieval/pipeline.py:SOURCE_WEIGHTS; retrieval/arms.py:source_weights]. `run_retrieval` passes it to `reciprocal_rank_fusion` as `weights` and records it in the `fuse:rrf` stage metadata.
- Flag-gated LLM rewrites in `retrieval/rewrite.py` (both are `async`; each costs one LLM call via `_complete`):
  - `generate_hyde_document(query) -> str | None`: returns `None` when `settings.HYDE_ENABLED` is off. Otherwise it asks the model for a 2-4 sentence hypothetical answer passage (`max_tokens=200`) used only as a dense retrieval probe, never shown to a user. It returns `None` on any exception or empty text.
  - `generate_query_variants(query) -> list[str]`: returns `[]` when `settings.MULTI_QUERY_ENABLED` is off. Otherwise it asks for `max(1, settings.MULTI_QUERY_COUNT)` alternative queries, one per line, strips list markers, drops candidates shorter than 3 characters and case-insensitive duplicates of the original or of each other, and returns at most that many. It returns `[]` on any exception.
  - `rewrite_query` calls both only when their flags are on and records `"hyde"` / `"multi_query"` in `RewrittenQuery.methods` [retrieval/rewrite.py:rewrite_query].

## Invariants
- `run_retrieval` raises `ValueError` without a `user_id`. An unparseable (non-UUID) scope fails closed: it records a `scope` stage and returns an empty trace [retrieval/pipeline.py:run_retrieval].
- All source arms require `user_id` and raise `ValueError` without it [retrieval/sources.py:_require_user_id, search_graph, search_memory].
- No arm is reachable by an LLM. The arms are called directly by the pipeline [retrieval/sources.py module docstring].
- RRF requires 1-based ranks and a positive `k`. Violations raise `ValueError` [retrieval/fusion.py:reciprocal_rank_fusion].
- RRF ties break on source count, then best rank, then text, which makes the order deterministic [retrieval/fusion.py:reciprocal_rank_fusion].
- `dedup_key` is source-independent. It uses `chunk:<id>` when an id exists, otherwise normalized text [retrieval/contracts.py:RetrievedChunk.dedup_key].
- Citation labels are assigned once, after fusion, as `[1]`, `[2]`, and so on [retrieval/fusion.py:assign_citation_labels].
- `RetrievalTrace.has_context` is false for empty `final_chunks`. That is an honest "no context" outcome, not an error [retrieval/contracts.py].
- Arms are resolved by `fn_name` on the pipeline module's namespace. The imports in `pipeline.py` are the test patch seam and must not be removed [retrieval/arms.py:ArmSpec; retrieval/pipeline.py imports].
- DB arms share the caller's session and run serially inside savepoints. External arms run concurrently [retrieval/arms.py module docstring; retrieval/pipeline.py:_run_db_arms_serially].
- `generate_hyde_document` and `generate_query_variants` never raise on LLM failure. They log a warning and return `None` / `[]` [retrieval/rewrite.py].
- Rerank failure degrades to the fused order and never raises [retrieval/rerank.py module docstring].
- Graph and memory arms return `[]` on failure rather than raising [retrieval/sources.py:search_graph, search_memory].

## Side Effects
- PostgreSQL reads on `Chunk` and `Message`. `SET LOCAL hnsw.ef_search` is attempted per session [retrieval/sources.py:_set_ef_search].
- Neo4j reads through `graph_search.find_related_entities` [retrieval/sources.py:search_graph].
- Mem0 reads run in `asyncio.to_thread` [retrieval/sources.py:search_memory].
- Optional embedding calls for the HyDE and multi-query probes via `embed_text_async_safe` [retrieval/pipeline.py:run_retrieval].
- Optional LLM calls via `rewrite._complete` when `HYDE_ENABLED` or `MULTI_QUERY_ENABLED` is set [retrieval/rewrite.py:rewrite_query].
- Optional cross-encoder inference via `reranker.rerank_async` [retrieval/rerank.py:rerank_fused].

## Verification
- Run: `uv run pytest`
