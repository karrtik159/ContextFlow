# alembic

## Overview
Alembic environment for the async SQLAlchemy PostgreSQL schema. Script location is set in `alembic.ini` (`script_location = %(here)s/alembic`).

## Interface
- `env.py` - sets `sqlalchemy.url` from `settings.database_url`; `import_models("app.models")` walks every module under `app.models` via `pkgutil.walk_packages` so autogenerate sees all tables; `target_metadata = Base.metadata` (from `app.core.db`). Runs migrations online through an async engine, or offline with literal binds.
- `script.py.mako` - revision template; `README` - stock Alembic file.
- `versions/` - [./versions/README.md](./versions/README.md) - linear revision chain.

## Invariants
- `env.py` has no `include_object` / table-exclusion filter; Mem0 exclusion is by convention only (the no-op revision `249a56ed13b9` states Mem0 tables are not Alembic-managed). Autogenerate only sees tables defined under `app.models`.
- New model modules must live under `app.models` to be detected.

## Side Effects
- Overrides the `.ini` database URL at import time; connects to PostgreSQL when run online; applies `fileConfig` logging.

## Verification
- Run: `uv run alembic upgrade head`
