# ContextFlow: Hybrid Graph + Vector RAG for Voice-Enabled AI

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135%2B-green.svg)

ContextFlow is a developer-first AI stack for conversational applications that require both semantic recall and structured, explainable memory.

It is built around a hybrid retrieval architecture:
- **Vector embeddings** in PostgreSQL/pgvector for semantic similarity over Corpus Chunks and conversation Messages.
- **Knowledge Graph** relationships in Neo4j for multi-hop and entity-linked Evidence.
- **Long-Term Memory** in Mem0 for persistent user facts and preference continuity.
- **Live voice transport** in a separate LiveKit worker so audio stays decoupled from knowledge retrieval.

## What This Project Solves

- Tenant-scoped search over a User's Document Corpus and conversation Messages
- Citation-validated Grounded Answers when Evidence is available (grounding is earned, not assumed)
- Persistent Long-Term Memory and User-specific context
- Independent voice worker deployment with LiveKit (Context Prefetch is suggestive; Grounded Answers come from `/rag/query`)

## Architecture & Technology Stack

| Component | Technology | Status | Description |
| :--- | :--- | :--- | :--- |
| **Backend Framework** | **FastAPI** | required | Async API for RAG, auth, corpus, and streaming. |
| **Database (Relational)** | **PostgreSQL + SQLAlchemy 2.0** | required | Async ORM with connection pooling via `asyncpg`. |
| **Database (Vector)** | **PostgreSQL + pgvector** | required | Embeddings for Corpus Chunks and Messages (HNSW/cosine). |
| **Graph Database** | **Neo4j** | required | Knowledge Graph + Semantic Answer Cache. |
| **CRUD Layer** | **FastCRUD + Pydantic V2** | required | Schema-driven CRUD with Alembic migrations. |
| **Retrieval** | **Deterministic pipeline** | required | Hybrid retrieval, fusion, optional rewrite/rerank in `app/services/retrieval/`. |
| **Answer synthesis** | **CrewAI** | required | Tool-less SupportCrew synthesis; MemoryCrew for Long-Term Memory writes. |
| **Memory Engine** | **Mem0** | required | Long-Term Memory backed by its own pgvector collection + Neo4j store. |
| **Real-Time Voice** | **LiveKit** | required (voice) | Isolated worker: WebRTC, STT/TTS, turn detection; HTTP to the backend. |
| **Frontend Testing Harness** | **Gradio** | optional | `uv sync --extra demo` — chat/debug harness, not a production UI. |
| **Evaluation** | **RAGAS** | optional | Answer-level eval under `tests/test_eval/` and `scripts/run_ragas_eval.py`. |
| **Observability** | **LangSmith** | optional | Telemetry when `LANGSMITH_API_KEY` is set; not required for RAG. |
| **Cache & Session** | **Redis** | removed / unused | Not used by the app (rate limiting is in-process). Compose/`.env` may still mention Redis until a later cleanup. |

## Project Structure

```text
ContextFlow/
├── app/                       # FastAPI backend (retrieval, RAG, auth, corpus)
├── agents/
│   ├── voice/                 # LiveKit voice worker (standalone uv project)
│   │   ├── src/agent.py       # Voice entrypoint
│   │   └── pyproject.toml     # Isolated deps (livekit-agents, httpx)
│   └── crews/                 # CrewAI Support + Memory crews
├── tests/                     # pytest (API, agents, eval)
├── scripts/                   # Eval and maintenance CLIs
├── demo/                      # Gradio test harness
├── docker/                    # Postgres init (extensions)
├── alembic/                   # Database migrations
├── docker-compose.yml         # Dev stack (FastAPI, voice worker, Postgres, Neo4j; Redis leftover)
└── pyproject.toml             # Backend dependencies
```

### Voice isolation

`crewai` and `livekit-agents` pin conflicting `opentelemetry-sdk` versions, so the voice worker is a **separate uv project** and never imports `app.*`.

1. **Voice worker (`agents/voice`)** — LiveKit Cloud, STT/TTS, turn detection. Python `>=3.11,<3.12`.
2. **FastAPI backend** — retrieval pipeline, synthesis, Postgres + Neo4j. Python `>=3.11,<3.13`.
3. **Integration** — worker calls `POST /api/v1/context/prefetch` (suggestive Message context) and `POST /api/v1/rag/query` (Knowledge Query) over HTTP with `X-RAG-Service-Token`.

## Subdirectories & System Boundaries

- **app**: [app/README.md](./app/README.md) - FastAPI backend package (`app.main:app`, health routes) and its subpackages:
  - [api](./app/api/README.md) / [v1 routes](./app/api/v1/README.md) - `/api/v1` router and auth/scope dependencies (`resolve_rag_user_id`).
  - [core](./app/core/README.md) - settings, async DB, security, app factory/lifespan, rate limit, metrics, telemetry.
  - [services](./app/services/README.md) - RAG orchestration, grounding, embeddings, LLM provider, semantic cache; children [retrieval](./app/services/retrieval/README.md), [corpus](./app/services/corpus/README.md), [harness](./app/services/harness/README.md), [chunkers](./app/services/chunkers/README.md).
  - [models](./app/models/README.md), [schemas](./app/schemas/README.md), [memory](./app/memory/README.md), [evals](./app/evals/README.md).
- **agents**: [agents/README.md](./agents/README.md) - [crews](./agents/crews/README.md) (SupportCrew, MemoryCrew; [tools](./agents/crews/tools/README.md)), [harness](./agents/harness/README.md) (Skill files), [voice](./agents/voice/README.md) (standalone uv project; [src](./agents/voice/src/README.md)).
- **alembic**: [alembic/README.md](./alembic/README.md) - async migration environment; [versions](./alembic/versions/README.md) lists the revision chain.
- **scripts**: [scripts/README.md](./scripts/README.md) - eval and maintenance CLIs.
- **demo**: [demo/README.md](./demo/README.md) - Gradio harness that talks to a running backend over HTTP.
- **docker**: [docker/README.md](./docker/README.md) - [postgres](./docker/postgres/README.md) `init.sql` (extensions). `Dockerfile` and `docker-compose.yml` live at the repo root.
- `tests/` and `docs/` have no contract files; `docs/adr/` holds the ADR for the adaptive agent harness.

## Global Invariants

- Every store the RAG path reads is User-owned; retrieval functions require `user_id` and raise `ValueError` without it. Tenant scope is a constructor argument for crews and tools, never a prompt or tool argument.
- `agents/voice` never imports `app.*`; it reaches the backend only over HTTP with `X-RAG-Service-Token`.
- Embedding width is `settings.EMBEDDING_DIMENSIONS` for `Message.embedding`, `Chunk.embedding` and the Neo4j `semantic_cache_index`.
- Mem0 tables are not managed by Alembic.
- `routed_to` values are part of the observability contract; see [app/services](./app/services/README.md) and [app/api/v1](./app/api/v1/README.md).

## Global Side Effects

- PostgreSQL (relational tables, pgvector), Neo4j (Knowledge Graph and Semantic Answer Cache), Mem0 storage.
- Outbound calls to the configured LLM and embedding providers, LiveKit, and optionally LangSmith.

## System Verification

- Run: `uv run pytest` (backend)
- Run: `cd agents/voice && uv run pytest` (voice worker, separate env)

## Getting Started

### 1. Prerequisites

- **Python:** `>=3.11,<3.13` for the backend; `>=3.11,<3.12` for the voice worker
- **Databases:** PostgreSQL 15+ (with `pgvector`), Neo4j 5+ (Redis is not required)
- **Package Manager:** `uv`

### 2. Environment Setup

```bash
cp .env.example .env
```

Update values for your environment:
- `OPENAI_API_KEY` or provider-specific credentials
- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` if using voice
- `RAG_SERVICE_TOKEN` for internal worker authentication
- `POSTGRES_*` and `NEO4J_*` if you are not using the Docker defaults
- `REDIS_*` in `.env.example` is unused by the app today

> Tip: Docker Compose overrides database hostnames for container networking, so local Docker startup usually works without changing hosts in `.env`.

### 3. Running the Application

#### Method A: Full stack with Docker Compose (recommended)

```bash
docker compose --profile dev --profile voice-dev up -d --build
```

```bash
docker compose logs -f
docker compose down
```

#### Method B: Local setup without Docker

If you already run PostgreSQL and Neo4j locally, start the backend and voice worker in separate terminals.

**Terminal 1: FastAPI backend**
```bash
uv sync
uv run uvicorn app.main:app --reload
```

**Terminal 2: LiveKit voice worker**
```bash
cd agents/voice
uv sync
uv run python src/agent.py dev
```

#### Method C: Gradio test harness (optional)

```bash
uv sync --extra demo
uv run python demo/gradio_app.py
```

## Testing

```bash
# Backend tests
uv run pytest

# RAGAS answer-level eval (needs OPENAI_API_KEY)
uv run pytest tests/test_eval/

# Retrieval metrics / golden set
uv run python scripts/run_retrieval_eval.py --k 3

# Voice worker tests (isolated env)
cd agents/voice
uv run pytest
```

### Evaluation notes

- **RAGAS** — answer-level evaluation; entrypoints: `app/evals/ragas_framework.py`, `scripts/run_ragas_eval.py` (needs a running backend + `OPENAI_API_KEY`). Fixtures: `tests/test_eval/fixtures/ragas_cases.json`.
- **Retrieval eval** — labelled golden set via `scripts/run_retrieval_eval.py`.
- **LangSmith** — optional OpenTelemetry export when `LANGSMITH_API_KEY` is set; not part of the required eval stack.

## Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

Distributed under the MIT License. See `LICENSE` for more information.
