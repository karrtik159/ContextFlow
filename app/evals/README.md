# app/evals

## Overview
Evaluation utilities for RAG quality: a golden-set loader with marker-based relevance labels, pure retrieval-ranking metrics, and a RAGAS harness that drives a running backend over HTTP.

## Interface
- `golden_set.py`
  - `DEFAULT_GOLDEN_SET` (`tests/test_eval/fixtures/golden_set.json`), `NOT_IN_CORPUS`, `UNANSWERABLE_CATEGORIES`.
  - Frozen dataclasses `GoldenDocument`, `RelevanceLabel`, `GoldenQuery` (property `is_unanswerable`); `GoldenSet` (properties `answerable`, `unanswerable`).
  - `load_golden_set(path)`, `resolve_relevant_chunk_ids(labels, *, chunks_by_document)`.
- `retrieval_metrics.py`
  - `recall_at_k`, `precision_at_k`, `reciprocal_rank`, `dcg_at_k`, `ndcg_at_k`, `hit_rate`, `score_query` -> `QueryScore`, `aggregate`.
- `ragas_framework.py`
  - `EvalCase` (pydantic; `to_ragas_record()`), `FastAPIRagTarget` (`answer()`), `load_eval_cases`, `materialize_responses`, `build_evaluation_dataset`, `select_metric_names`, `build_metrics`, `build_judges`, `evaluate_cases`, `summarise_result`, `METRIC_NAME_ORDER`.

## Invariants
- Relevance is labelled by (document key, marker substring), not chunk id (`golden_set.py` module docstring).
- `load_golden_set` raises `ValueError` for a label naming an unknown document or a `category` outside `UNANSWERABLE_CATEGORIES`.
- `resolve_relevant_chunk_ids` raises `ValueError` if a label matches no chunk (never silently scored as a miss).
- `is_unanswerable` is true when `relevant` is empty or `reference == NOT_IN_CORPUS`.
- `retrieval_metrics.py` functions are pure (no I/O, config, or models). `precision_at_k` divides by `k` and raises `ValueError` for `k <= 0`. `recall_at_k` and `ndcg_at_k` return 0.0 when no item is relevant.
- `FastAPIRagTarget._request_json` authenticates with `X-RAG-Service-Token` from `settings.RAG_SERVICE_TOKEN` and raises `RuntimeError` if it is empty; `answer()` raises `RuntimeError` on an empty/missing answer.
- `select_metric_names` always includes `answer_relevancy`; the other metrics require references and/or retrieved contexts on all cases.

## Side Effects
- `ragas_framework.py` imports `ragas`, `httpx`, `pydantic` at module import and `app.services.llm_provider`.
- `FastAPIRagTarget._request_json` makes a blocking HTTP `POST /api/v1/rag/query`.
- `build_judges` constructs LangChain OpenAI/HuggingFace clients (model overridable via env `RAGAS_EVAL_LLM`, `RAGAS_EVAL_EMBEDDING_MODEL`); `evaluate_cases` calls the judge LLM.
- `load_golden_set` / `load_eval_cases` read JSON from disk.

## Verification
- Run: `uv run pytest tests/test_eval/` (RAGAS-dependent tests need `OPENAI_API_KEY`)
