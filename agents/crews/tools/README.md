# agents/crews/tools

## Overview
CrewAI custom tools and the sync-to-async bridge they rely on. `MemoryStoreTool` is the only LLM-facing tool left; retrieval tools were removed (see module docstring in [mem0_tool.py:module]).

## Interface
- `run_async(coro)` [async_bridge.py:run_async] - runs a coroutine on a per-thread cached event loop (`threading.local`) from sync tool code.
- `MemoryStoreInput` [mem0_tool.py:MemoryStoreInput] - args schema with a single `content` field.
- `MemoryStoreTool` [mem0_tool.py:MemoryStoreTool] - `name="memory_store"`; `_run(content)` stores via `Mem0Service.add_memory`.

## Invariants
- `user_id` is a pydantic field on `MemoryStoreTool` and is absent from `MemoryStoreInput` [mem0_tool.py:MemoryStoreTool, MemoryStoreInput]; the LLM cannot supply it.
- Tools use `run_async()` instead of `asyncio.run()` [async_bridge.py:run_async docstring].
- `_run` skips low-signal content when `clean_memory_content` returns `None`; errors are returned as strings, not raised [mem0_tool.py:MemoryStoreTool._run].
- The per-thread loop is never closed [async_bridge.py:run_async].

## Side Effects
- `MemoryStoreTool._run` writes to Mem0 (blocking) [mem0_tool.py:Mem0Service.add_memory]; imports `app.memory.mem0_service` lazily.
- `run_async` creates and caches an event loop per thread [async_bridge.py:_thread_local].

## Verification
- Run: `uv run pytest`
