# agents/crews

## Overview
Two CrewAI `@CrewBase` crews, both `Process.sequential`, with prompts in YAML under `config/`. Tenant scope is a constructor argument.

## Interface
- `SupportCrew(user_id)` [support_crew.py:SupportCrew] - one tool-less `answer_synthesizer` agent (`max_iter=1`), task `synthesize_answer`, `memory=False`, `max_execution_time=30`. Config: `config/support_agents.yaml`, `config/support_tasks.yaml`. Task template inputs: `{query}`, `{context}` [config/support_tasks.yaml:synthesize_answer].
- `MemoryCrew(user_id)` [memory_crew.py:MemoryCrew] - `entity_extractor` then `graph_updater` (holds `MemoryStoreTool(user_id=...)`), `memory=True`, `max_execution_time=60`. Config: `config/memory_agents.yaml`, `config/memory_tasks.yaml`. Input: `{transcript}` [config/memory_tasks.yaml:extract_entities].
- Subpackage: [tools](./tools/README.md).

## Invariants
- Both constructors raise `ValueError` on empty `user_id` [support_crew.py:SupportCrew.__init__, memory_crew.py:MemoryCrew.__init__].
- No `super().__init__()` in crew `__init__` (metaclass rebuild) [support_crew.py:SupportCrew.__init__ comment].
- `answer_synthesizer` has `tools=[]` [support_crew.py:answer_synthesizer].
- Memory task treats the transcript as untrusted [config/memory_tasks.yaml:extract_entities]; support task treats context as untrusted data and requires bracket citations [config/support_tasks.yaml:synthesize_answer].
- LLM and embedder come from `build_crewai_llm` / `build_crewai_embedder` [support_crew.py, memory_crew.py imports from app.services.llm_provider].

## Side Effects
- Kickoff makes blocking LLM calls. `MemoryCrew` writes to Mem0 through its tool, with `memory=True` and `cache=True` [memory_crew.py:crew]. `SupportCrew` uses `cache=True` [support_crew.py:crew].

## Verification
- Run: `uv run pytest`
