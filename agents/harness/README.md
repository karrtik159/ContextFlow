# agents/harness

## Overview
Package for product RAG Skills of the Adaptive Agent Harness, not developer skills [__init__.py:module docstring]. `__init__.py` defines no symbols; the directory otherwise holds only skill definition files.

## Interface
- Skills (SKILL.md only, no READMEs):
  - [graph-expand](./skills/graph-expand/SKILL.md)
  - [multi-hop-decompose](./skills/multi-hop-decompose/SKILL.md)
  - [retry-on-insufficient](./skills/retry-on-insufficient/SKILL.md)
  - [single-shot-knowledge](./skills/single-shot-knowledge/SKILL.md)

## Invariants
- None

## Side Effects
- None

## Verification
- Run: `uv run pytest`
