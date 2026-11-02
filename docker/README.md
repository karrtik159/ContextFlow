# docker

## Overview
Container support files. The only subdirectory is `postgres/`; `docker/` has no direct files. The root-level `Dockerfile` and `docker-compose.yml` live outside this directory (repository root) and `docker-compose.yml` references `./docker/postgres/init.sql`.

## Subdirectories & Boundaries
- postgres: [./postgres/README.md](./postgres/README.md) - `init.sql` enabling the `vector`, `pg_trgm`, and `uuid-ossp` extensions on first DB startup.
