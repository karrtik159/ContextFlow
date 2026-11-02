# scripts

## Overview
Operator and evaluation CLIs, run from the repo root with `uv run python scripts/<name>.py`.

## Interface
- `run_eval.py` - single eval entry point; runs retrieval eval, optionally RAGAS. Flags: `--k`, `--sweep-threshold`, `--generation`, `--api-base-url` (default `http://127.0.0.1:8000`), `--json`. Shells out via `subprocess` to the scripts below.
- `run_retrieval_eval.py` - ingests the golden corpus into a scratch schema and scores the real retrieval pipeline (recall@k, MRR, nDCG@k). Flags: `--k` (default `settings.RETRIEVAL_TOP_K`), `--min-similarity`, `--sweep-threshold`, `--ablate`, `--sufficiency`, `--sufficiency-max-uncovered`, `--sweep-rerank`, `--golden-set` (default `tests/test_eval/fixtures/golden_set.json`), `--json`. Functions: `build_corpus`, `evaluate`, `ablate`, `sweep_rerank`, `sweep_threshold`, `print_report`.
- `run_ragas_eval.py` - RAGAS against a running backend using `app.evals.ragas_framework`. Flags: `--dataset` (default `tests/test_eval/fixtures/ragas_cases.json`), `--api-base-url`, `--output` (default `tests/test_eval/last_ragas_summary.json`).
- `rechunk_corpus.py` - re-chunks and re-embeds documents whose chunks have a `chunker_version` older than `chunking.CHUNKER_VERSION`. Flags: `--apply` (default is dry run), `--user <uuid>`.
- `--ablate` compares four configurations: dense only, plus sparse, plus rerank, and both.

## Invariants
- `run_retrieval_eval.py` stubs the graph and memory arms (`_install_arm_stubs`); it measures dense corpus arm + fusion + thresholding only, and neither starts the API nor calls RAGAS.
- `EMBEDDING_DIMENSIONS` must match the provider and pgvector column; a local `EMBEDDING_PROVIDER=huggingface` run wants its own database.
- `rechunk_corpus.py` only selects documents with `raw_text`; it runs serially, one document per transaction, and emits one `corpus_changed` per affected tenant at the end.
- The RAGAS generation eval needs a running backend and a judge LLM (costs money).

## Side Effects
- Retrieval eval writes to PostgreSQL (scratch schema) and calls the embedding provider.
- `rechunk_corpus.py --apply` deletes and re-inserts chunks and invalidates cached answers via the corpus epoch.
- RAGAS scripts call the backend and the judge LLM and write summary/JSON output files.

## Verification
- Run: `uv run python scripts/run_retrieval_eval.py --k 3`
