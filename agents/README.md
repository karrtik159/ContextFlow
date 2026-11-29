# agents

## System Overview
Agent definitions decoupled from `app` [__init__.py]: CrewAI crews, a package of harness skills, and a separate LiveKit voice worker project.

## Subdirectories & System Boundaries
- crews: [./crews/README.md](./crews/README.md) - SupportCrew (synthesis) and MemoryCrew (background memory writes); tools in [./crews/tools/README.md](./crews/tools/README.md).
- harness: [./harness/README.md](./harness/README.md) - Adaptive Agent Harness product RAG skills (SKILL.md files).
- voice: [./voice/README.md](./voice/README.md) - standalone uv project; sources in [./voice/src/README.md](./voice/src/README.md).

## Global Invariants
- Crews take tenant `user_id` as a constructor argument and reject empty values [crews/support_crew.py, crews/memory_crew.py].
- `voice` is a separate project and communicates with the backend only via HTTP [voice/pyproject.toml, voice/src/rag_service.py].

## Global Side Effects
- Crews call LLMs and (MemoryCrew) write to Mem0; the voice worker connects to LiveKit and the backend API.

## System Verification
- Run: `uv run pytest` (backend); `cd agents/voice && uv run pytest` (voice)
