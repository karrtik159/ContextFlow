# agents/voice

## Overview
Standalone uv project (`contextflow_dev-voice-worker`, Python `>=3.11, <3.12`) for the LiveKit voice agent worker [pyproject.toml:project]. Separate venv and lockfile from the root project.

## Interface
- Sources: [src](./src/README.md).
- Packaging: `Dockerfile`, `pyproject.toml`, `uv.lock`; dependencies include `livekit-agents`, `httpx`, `python-dotenv` [pyproject.toml:dependencies].
- Run: `uv run python src/agent.py dev` (per [src/agent.py] docstring).

## Invariants
- pytest `asyncio_mode = "auto"` [pyproject.toml:tool.pytest.ini_options].
- Reaches the backend over HTTP only [src/rag_service.py].

## Side Effects
- Connects to LiveKit and the backend HTTP API (see [src](./src/README.md)).

## Verification
- Run: `cd agents/voice && uv run pytest`
