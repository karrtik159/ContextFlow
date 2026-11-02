# docker/postgres

## Overview
Bootstrap SQL for the dev PostgreSQL container (`pgvector/pgvector:pg16`). Mounted read-only by `docker-compose.yml` as `/docker-entrypoint-initdb.d/01-init.sql`.

## Interface
- `init.sql` - runs `CREATE EXTENSION IF NOT EXISTS` for `vector`, `pg_trgm`, and `"uuid-ossp"`, then emits a `RAISE NOTICE` in a `DO` block.

## Invariants
- Every statement is `IF NOT EXISTS`, so re-running is idempotent.
- The `vector` extension must exist before Alembic creates `Vector(...)` columns (`messages.embedding`, `chunks.embedding`).
- The Docker entrypoint only runs this on first initialization of an empty data volume (`postgres_data`); it does not re-run on an existing volume.

## Side Effects
- Installs three extensions into the `contextflow_dev` database on first container start.

## Verification
- Run: `docker compose --profile dev up -d postgres`, then `psql -U postgres -d contextflow_dev -c "\dx"`.
