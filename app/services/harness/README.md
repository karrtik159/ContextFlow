# harness

## Overview
The Adaptive Agent Harness is a budgeted loop over Skills and tenant-bound tools, layered on top of the Evidence Engine in `app/services/retrieval`. It is not CrewAI. Product Skills are loaded from `agents/harness/skills/*/SKILL.md` [harness/__init__.py docstring; harness/skills.py:DEFAULT_SKILLS_DIR]. It runs when the complexity gate returns `needs_plan`, when a Skill matches, or when retrieval returns no context. In the no-context case the retry skill is used [harness/loop.py:try_harness_before_retrieve; rag_service.py:answer_knowledge_query].

## Interface
- Package exports: `HarnessBudget`, `PlanNode`, `RetrievalPlan`, `SkillMeta`, `classify_complexity`, `heuristic_complexity`, `get_skill`, `load_skill_index`, `match_escalation_skill`, `run_harness`, `try_harness_before_retrieve` [harness/__init__.py:__all__].
- `try_harness_before_retrieve(db, *, user_id, original_query, retrieval_query, query_embedding, retrieve_fn)` returns `None` when `HARNESS_ENABLED` is off, or when the query is not `needs_plan` and no Skill matches. Otherwise it calls `run_harness` [harness/loop.py].
- `run_harness(..., skill_name, retrieve_fn, initial_trace=None)` dispatches to one of these skills and then synthesizes. It returns a `RagOutcome` with `routed_to="harness"` [harness/loop.py:run_harness]:
  - `retry-on-insufficient`
  - `graph-expand`
  - `multi-hop-decompose`
  - any other name, which runs single-shot
- `rewrite_for_retry(query)` is a deterministic rewrite built from identifiers plus salient terms, with no LLM call [harness/loop.py].
- `HarnessBudget` is a dataclass with `can_round`, `start_round`, `remaining_llm`, `can_llm`, `spend_llm` and `spend_synthesis` [harness/budget.py].
- `heuristic_complexity(query)` and `classify_complexity(query)` return `"simple"` or `"needs_plan"` [harness/complexity.py].
- `PlanNode` has `id`, `query`, `depends_on` and `tool`, where `tool` is one of `retrieve_evidence`, `expand_graph`, `read_document`. `RetrievalPlan` has `skill`, `nodes`, `rationale` and `ready(completed)` [harness/plan.py].
- `SkillMeta`, `load_skill_index`, `get_skill_index`, `get_skill`, `reset_skill_index` and `match_escalation_skill` [harness/skills.py].
- Tools are Pydantic models, not CrewAI tools [harness/tools.py]:
  - `RetrieveEvidenceTool`
  - `ExpandGraphTool`
  - `ReadDocumentTool`
  - `AssessSufficiencyTool`
  - `DecomposeQueryTool`
  - `HARNESS_TOOL_PAIRS` pairs each tool with its input schema.
- LLM-facing input models, none of which carry `user_id` [harness/tools.py]:
  - `RetrieveEvidenceInput`: `query: str`.
  - `ExpandGraphInput`: `entity_or_query: str`, an entity name or relational query for one extra graph hop.
  - `ReadDocumentInput`: `document_id: str`, the UUID of a `Document` owned by the current User.
  - `AssessSufficiencyInput`: `query: str` and `chunk_ids: list[str]` (default empty), the citation labels or chunk UUIDs already in hand. They are not used to fetch new Evidence.
  - `DecomposeQueryInput`: `query: str`, the multi-hop question to split into subqueries.

## Invariants
- `HarnessBudget` defaults come from `settings.HARNESS_MAX_ROUNDS` and `settings.HARNESS_MAX_LLM_CALLS`. By default one LLM slot is reserved for synthesis [harness/budget.py:__post_init__, remaining_llm].
- `run_harness` caps rounds at the Skill's `max_rounds` [harness/loop.py:run_harness].
- `run_harness` abstains with `reason="no_context"` when the trace has no context. It abstains with `reason="harness_budget_exhausted"` when the synthesis slot cannot be spent. Both abstentions return `grounded=False` [harness/loop.py:run_harness].
- Synthesis goes through `complete_knowledge_answer`, which keeps the synthesizer tool-less [harness/loop.py:run_harness].
- `user_id` is a required tool field and is absent from the LLM-facing `args_schema` classes. A falsy value raises `ValueError` [harness/tools.py:_require_user_id; RetrieveEvidenceInput].
- Dependent plan nodes see summaries (counts, labels, scores), not raw chunk text [harness/plan.py:PlanNode; harness/tools.py:evidence_summary].
- `classify_complexity` fails toward `simple`. The LLM fallback runs only when `settings.HARNESS_COMPLEXITY_LLM` is on [harness/complexity.py:classify_complexity].
- `match_escalation_skill` never returns `single-shot-knowledge` or `retry-on-insufficient` [harness/skills.py:_NON_ESCALATION].
- Merged chunks are de-duplicated by `dedup_key` and relabelled `[n]` [harness/loop.py:_merge_chunks].
- `DecomposeQueryTool` returns at most 4 subqueries and falls back to `[query]` [harness/tools.py:DecomposeQueryTool].

## Side Effects
- Calls `run_retrieval` through `retrieve_fn`, which does DB, Neo4j and Mem0 reads [harness/tools.py:RetrieveEvidenceTool].
- Calls `search_graph` with `max_hops=2` [harness/tools.py:ExpandGraphTool].
- `ReadDocumentTool` reads a `Document`'s `raw_text` through the DB [harness/tools.py:ReadDocumentTool].
- Makes LLM calls through the `llm_provider` client in the optional complexity classifier, the decompose tool, and the plan emitter. It records usage via `usage.record_response_usage` [harness/complexity.py; harness/tools.py:DecomposeQueryTool; harness/loop.py:_emit_plan].
- Reads Skill files from disk at `load_skill_index` and stores them in a module-level index guarded by a lock [harness/skills.py].
- Appends `StageRecord`s to the `RetrievalTrace` [harness/loop.py].

## Verification
- Run: `uv run pytest`
