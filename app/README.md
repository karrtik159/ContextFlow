# app

## Overview

The FastAPI backend package. `main.py` builds the ASGI application from `app.core.setup.create_application` and mounts the `/api/v1` router; the subpackages hold the HTTP layer, shared infrastructure, persistence models, schemas, the RAG service layer, the Mem0 integration and eval utilities. The voice worker in `agents/voice` is a separate project and does not import this package.

## Interface

- `main.py:app` - the ASGI application, created with `create_application(router=api_router, settings=settings, create_tables_on_start=True)`.
- `main.py` health routes (all tagged `Health`):
  - `GET /health` - liveness only (`health_check`).
  - `GET /health/ready` - readiness (`readiness_check`); probes PostgreSQL and Neo4j and returns 200 or 503.
  - `GET /health/metrics` - per-process counters from `app.core.metrics.snapshot` (`metrics_snapshot`).
- Subpackages:
  - [api](./api/README.md) - router aggregation, auth and scope dependencies; [v1 routes](./api/v1/README.md).
  - [core](./core/README.md) - settings, DB engine, security, app factory/lifespan, rate limit, metrics, telemetry.
  - [evals](./evals/README.md) - golden set loader, retrieval metrics, RAGAS harness.
  - [memory](./memory/README.md) - Mem0 client wrapper.
  - [models](./models/README.md) - SQLAlchemy ORM models.
  - [schemas](./schemas/README.md) - Pydantic schemas.
  - [services](./services/README.md) - RAG orchestration, retrieval, corpus, harness, cache, embeddings, LLM provider.

## Invariants

- `main.py:_run_probe` bounds each readiness probe to `_PROBE_TIMEOUT_S` (5.0 s); a timeout is reported as `"Timeout"`.
- `main.py:readiness_check` returns only the exception class name per dependency; detail goes to the log.
- `main.py:app` passes `create_tables_on_start=True`, so `create_all` runs at startup alongside Alembic.
- The `app` package never depends on `agents/voice`; the voice worker reaches it over HTTP only.

## Side Effects

- Importing `app.main` constructs the application and, via `app.core`, the settings and DB engine (see [core](./core/README.md)).
- `/health/ready` opens a PostgreSQL connection and a Neo4j driver connection.

## Verification

- Run: `uv run pytest`
