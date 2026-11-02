# app/core

## Overview
Cross-cutting infrastructure: configuration, async DB engine, JWT/password security, app factory and lifespan, request-id correlation, in-process rate limiting and counters, and OpenTelemetry/LangSmith tracing.

## Interface
- `config.py`: single-concern `BaseSettings` classes (`AppSettings`, `EnvironmentSettings`, `CryptSettings`, `PostgresSettings`, `Neo4jSettings`, `CORSSettings`, `AISettings`, `RetrievalSettings`, `SparseRetrievalSettings`, `RerankSettings`, `SufficiencySettings`, `QueryRewriteSettings`, `LiveKitSettings`, `RAGServiceSettings`, `OpsSettings`, `SynthesisSettings`, `HarnessSettings`, `SemanticCacheSettings`, `ObservabilitySettings`, `UsageSettings`) composed into `Settings`; module singleton `settings`; `EnvironmentOption`; computed `database_url`/`POSTGRES_URI`. Env file is `<repo>/.env`, `case_sensitive=True`, `extra="ignore"`.
- `db.py`: `engine`, `async_session`, `Base` (DeclarativeBase), `get_db()`.
- `security.py`: `TokenType`, `hash_password`, `verify_password`, `authenticate_user`, `load_authorized_user`, `token_claims`, `create_access_token`, `create_refresh_token`, `verify_token`, `blacklist_token`.
- `setup.py`: `enforce_boot_security`, `resolve_cors_credentials`, `create_tables`, `lifespan_factory`, `create_application`.
- `request_context.py`: `RequestIDMiddleware`, `REQUEST_ID_HEADER` (`X-Request-ID`), `get_request_id`, `install_record_factory`.
- `rate_limit.py`: `check_rate_limit(key, *, limit=None)`, `reset_for_tests`.
- `metrics.py`: `increment(name, by=1)`, `snapshot()`, `reset_for_tests`.
- `telemetry.py`: `init_telemetry`, `shutdown_telemetry`.

## Invariants
- Secrets are `SecretStr` (`SECRET_KEY`, `RAG_SERVICE_TOKEN`, `LIVEKIT_API_SECRET`, API keys) [config.py].
- Non-local environments refuse to boot with the default `SECRET_KEY`; local only warns [setup.py:enforce_boot_security].
- CORS `allow_credentials` is forced false when `CORS_ORIGINS` contains `"*"` [setup.py:resolve_cors_credentials].
- `/docs`, `/redoc`, `/openapi.json` are registered only when `ENVIRONMENT != PRODUCTION` [setup.py:create_application].
- Passwords are SHA-256 pre-hashed then bcrypt [security.py:_prehash].
- `verify_token` decodes the signature first (no DB hit for junk), then checks the blacklist, then requires matching `token_type`; a missing `tv` claim counts as version 0 [security.py:verify_token].
- `load_authorized_user` is the single rule for token-based access: the User must exist, be active, and match the token's `tv` claim. `get_current_user` and `/refresh` both call it [security.py:load_authorized_user].
- `authenticate_user` rejects a Deactivated User after the password check, so login gives the same 401 as a wrong password [security.py:authenticate_user].
- The blacklist revokes the one token presented; `users.token_version` revokes all of a User's tokens [security.py].
- Rate limit: sliding 60 s window per key, per process, so limits are about four times looser under the Dockerfile's four workers than under the single-process dev compose service; 429 with `Retry-After`; no-op when `RATE_LIMIT_ENABLED` is false; prunes stale keys above 10,000 scopes [rate_limit.py].
- Counters are per-process and reset on restart [metrics.py].
- Inbound `X-Request-ID` is stripped to `[A-Za-z0-9._-]` and capped at 64 chars; default id is `"-"` outside a request [request_context.py].
- `init_telemetry` is idempotent and skips when `LANGSMITH_API_KEY` is empty (info locally, error elsewhere) [telemetry.py].
- `get_db` yields one session per request, commits after the handler, rolls back on exception [db.py:get_db].
- `EMBEDDING_DIMENSIONS` (1536 default) and `EMBEDDING_MAX_TOKENS` (8192 default) are coupled to `EMBEDDING_MODEL` [config.py:AISettings].

## Side Effects
- Importing `db.py` creates the async engine (pool_size 20, max_overflow 10, `pool_pre_ping`); `echo` when `ENVIRONMENT == "local"`.
- Importing `config.py` instantiates `Settings()` and reads `.env`.
- Lifespan startup, in order: `init_telemetry`, optional `create_tables` (`Base.metadata.create_all`), `init_semantic_cache`, `init_local_embedding_model`, `load_skill_index`; shutdown calls `shutdown_telemetry` and `close_driver` [setup.py:lifespan_factory].
- `create_application` calls `install_record_factory` (global logging record factory) and adds `RequestIDMiddleware` and CORS middleware.
- `init_telemetry` sets `LANGCHAIN_TRACING_V2`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` env defaults and instruments CrewAI, OpenAI and (when `LLM_PROVIDER == "google"`) Google GenAI.
- `blacklist_token` and `verify_token` use `token_blacklist_crud` (DB read/write); `authenticate_user` and `load_authorized_user` read users.

## Verification
- Run: `uv run pytest`
