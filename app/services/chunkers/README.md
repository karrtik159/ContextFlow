# chunkers

## Overview
Chunker registry that maps a `content_type` to a chunking strategy. It is the extension seam for non-markdown corpora; today every registered type resolves to the structural chunker in `app/services/chunking.py` [chunkers/__init__.py:_REGISTRY].

## Interface
- `ChunkerFn = Callable[..., list[Any]]`, which has the same call signature as `chunking.chunk_document` [chunkers/__init__.py:ChunkerFn].
- `register_chunker(content_type, chunker)` registers a strategy. It raises `ValueError` on an empty content type and logs a warning when it replaces an existing registration [chunkers/__init__.py:register_chunker].
- `resolve_chunker(content_type, *, default)` returns the registered chunker, or `default` for the sentinel and for unknown types [chunkers/__init__.py:resolve_chunker].
- Pre-registered types: `text/plain`, `text/markdown`, `text/x-markdown` [chunkers/__init__.py:_REGISTRY].

## Invariants
- Content types are lowercased and have their parameters stripped before lookup (`text/plain; charset=utf-8` becomes `text/plain`) [chunkers/__init__.py:_normalize].
- Known structural types resolve to the caller's own `default` binding, not to an import of `chunk_document`. This preserves the test seam of patching `store.chunk_document` [chunkers/__init__.py:resolve_chunker].
- An unknown content type falls back to `default` and logs a warning. It does not fail the ingest [chunkers/__init__.py:resolve_chunker].

## Side Effects
- Mutates the module-level `_REGISTRY` dict on `register_chunker` [chunkers/__init__.py:register_chunker].
- Emits warning logs on replacement and on unknown-type fallback [chunkers/__init__.py:logger].

## Verification
- Run: `uv run pytest`
