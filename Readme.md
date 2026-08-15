# 🎙️ ContextFlow: Hybrid Graph + Vector RAG for Voice-Enabled AI

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135%2B-green.svg)

ContextFlow is a developer-first AI stack for conversational applications that require both fast semantic recall and structured, explainable memory.

It is built around a hybrid retrieval architecture:
- **Vector embeddings** in PostgreSQL/pgvector for semantic similarity and fast context search.
- **Knowledge graph relationships** in Neo4j for multi-hop reasoning, entity linking, and relationship-aware retrieval.
- **Long-term memory** in Mem0 for persistent user profile extraction and preference continuity.
- **Live voice transport** in a separate LiveKit worker so audio, model orchestration, and memory reasoning remain decoupled.

This architecture is designed to keep the voice transport layer isolated from the knowledge retrieval layer, minimizing dependency conflicts and making the system easier to reason about.

## 🚀 What This Project Solves

- fast conversational search across users' message histories
- grounded responses using both graph and vector retrieval
- persistent memory and user-specific context
- independent voice worker deployment with LiveKit

## 🏗️ Architecture & Technology Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Backend Framework** | **FastAPI** | Async-first framework for real-time voice and streaming LLMs. |
| **Database (Relational)** | **PostgreSQL + SQLAlchemy 2.0** | Async ORM with connection pooling via `asyncpg`. |
| **Database (Vector)** | **PostgreSQL + pgvector** | Semantic similarity search — ACID-compliant, co-located with relational data. |
| **Graph Database** | **Neo4j** | Multi-hop relationship mapping for deep memory and reasoning. |
| **CRUD Layer** | **FastCRUD + Pydantic V2** | Schema-driven, zero-boilerplate CRUD with Alembic migrations. |
| **AI Orchestration** | **CrewAI** | Role-based multi-agent crews (Support, Memory) with YAML config. |
| **Memory Engine** | **Mem0** | Automated long-term user memory backed by pgvector + Neo4j. |
| **Real-Time Voice** | **LiveKit** | WebRTC audio, STT/TTS pipeline, turn detection, barge-in handling. |
| **Frontend Testing Harness** | **Gradio** | Rapid Python UI for chat demos, workflow validation, and RAG / memory debugging before a production frontend exists. |
| **Cache & Session** | **Redis** | Sub-millisecond session state and short-term context. |
| **Evaluation** | **RAGAS + LangSmith** | RAG quality metrics and full execution trace observability. |

## 📁 Project Structure

```text
ContextFlow/
├── app/                       # Main FastAPI application (CrewAI, DBs, Auth)
├── agents/
│   ├── voice/                 # 🎙️ LiveKit Voice Worker (Standalone uv project)
│   │   ├── src/agent.py       # Voice entrypoint
│   │   └── pyproject.toml     # Isolated dependencies (livekit-agents, httpx)
│   └── crews/                 # CrewAI orchestration (Support, Memory)
├── tests/                     # pytest (API, agents, RAGAS eval)
├── alembic/                   # Database migrations
├── docker-compose.yml         # Full stack deployment (FastAPI, Voice Worker, DBs)
└── pyproject.toml             # FastAPI Main Dependencies
```

### 🧱 Agent Architecture (Separation of Concerns)

To avoid dependency conflicts (specifically `opentelemetry-sdk` mismatches between `crewai` and `livekit-agents`), the Voice Agent runs as a **completely isolated process**.

1. **Voice Worker (`agents/voice`)**: Connects to LiveKit Cloud, streams STT/TTS, handles turn detection.
2. **FastAPI RAG Endpoint**: Runs CrewAI, connects to Postgres + Neo4j.
3. **Integration**: The Voice Worker calls `POST /api/v1/rag/query` over HTTP to fetch knowledge, keeping environments clean.

## 🛠️ Getting Started

### 1. Prerequisites
Ensure you have the following installed before proceeding:
- **Python:** 3.11+ (for FastAPI Backend) & 3.13 (for Voice Worker)
- **Databases:** PostgreSQL 15+ (with `pgvector`), Neo4j 5+, and a Redis Server (unless using Docker)
- **Package Manager:** `uv` (`pip install uv`)

### 2. Environment Setup
Before starting the application, configure the runtime values in `.env`:

```bash
cp .env.example .env
```

Then open `.env` and update the values for your environment:
- `OPENAI_API_KEY` or provider-specific credentials
- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` if using voice
- `RAG_SERVICE_TOKEN` for internal worker authentication
- `POSTGRES_*`, `NEO4J_*`, and `REDIS_*` only if you are not using the Docker defaults

> Tip: The Docker Compose services set container hostnames for the database services, so local Docker startup generally works without changing the host values in `.env`.

### 3. Running the Application
You can start the project using one of the following methods:

#### Method A: Full Stack with Docker Compose (Recommended)
This method starts the FastAPI backend, the LiveKit voice worker, and the supporting databases together.

```bash
docker compose --profile dev --profile voice-dev up -d --build
```

To follow logs:

```bash
docker compose logs -f
```

To stop the stack:

```bash
docker compose down
```

#### Method B: Local Setup without Docker
If you already run PostgreSQL, Neo4j, and Redis locally, start the backend and the voice worker in separate terminals.

**Terminal 1: Start the FastAPI backend**
```bash
uv sync
uv run uvicorn app.main:app --reload
```

**Terminal 2: Start the LiveKit voice worker**
```bash
cd agents/voice
uv sync
uv run python src/agent.py dev
```

#### Method C: Gradio Frontend Testing Harness
The repository includes an optional Gradio test harness for rapid API exploration and retrieval debugging.

```bash
uv sync --extra demo
uv run python demo/gradio_app.py
```

The repo includes an optional `demo` dependency group for a lightweight frontend testing surface with Gradio:

```bash
uv sync --extra demo
uv run python demo/gradio_app.py
```

Recommended design direction for the Gradio layer:

- Start with `gr.ChatInterface` for the fastest text-chat test harness around the FastAPI endpoints.
- Move to `gr.Blocks` once you need custom layout, feedback controls, session inspection, or side panels for memory / RAG debugging.
- Use tabs or grouped panels to separate core chat, memory inspection, and retrieval diagnostics during development.
- Treat Gradio as the **frontend testing platform**, not the long-term production UI.

Useful references:

- ChatInterface docs: https://www.gradio.app/docs/gradio/chatinterface
- Blocks guide: https://www.gradio.app/guides/creating-a-custom-chatbot-with-blocks
- API reference: https://www.gradio.app/docs

## 🧪 Testing

```bash
# FastAPI unit & integration tests
uv run pytest

# RAG quality evaluation (requires OpenAI API key)
uv run pytest tests/test_eval/

# Voice worker tests (isolated env)
cd agents/voice
uv run pytest
```

### RAGAS Evaluation

Initial RAGAS support is scaffolded for answer-level evaluation now, with a clean path to add retrieval metrics once the backend exposes retrieved contexts in an eval-friendly response.

```bash
# Requires OPENAI_API_KEY and a running FastAPI backend
uv run python scripts/run_ragas_eval.py
```

Current fixture dataset:

- `tests/test_eval/fixtures/ragas_cases.json`

Current framework entrypoints:

- `app/evals/ragas_framework.py`
- `scripts/run_ragas_eval.py`

## 🤝 Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
