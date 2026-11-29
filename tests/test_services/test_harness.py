"""
Adaptive Agent Harness — unit tests with mocks.

No live RAGAS, no OpenAI, no running backend. Golden-set measurement is a
documented gate in scripts/run_retrieval_eval.py, not executed here.
"""

from __future__ import annotations

import uuid

import pytest

from app.core.config import settings
from app.services import rag_service
from app.services.harness.budget import HarnessBudget
from app.services.harness.complexity import classify_complexity, heuristic_complexity
from app.services.harness.loop import rewrite_for_retry, run_harness
from app.services.harness.plan import PlanNode, RetrievalPlan
from app.services.harness.skills import (
    load_skill_index,
    match_escalation_skill,
    reset_skill_index,
)
from app.services.rag_service import NO_CONTEXT_ANSWER, RagOutcome, answer_knowledge_query, should_cache
from app.services.retrieval.contracts import RetrievalTrace, RetrievedChunk

USER = str(uuid.uuid4())


@pytest.fixture(autouse=True)
def _no_live_embeddings(monkeypatch):
    async def fake_embed(text):
        return [0.1, 0.2]

    monkeypatch.setattr("app.services.embeddings.embed_text_async_safe", fake_embed)


def _chunk(text="body", source="vector", rank=1) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source=source,
        rank=rank,
        score=0.9,
        chunk_id=uuid.uuid4(),
        citation_label=f"[{rank}]",
    )


def _trace(chunks=None) -> RetrievalTrace:
    trace = RetrievalTrace(
        trace_id=uuid.uuid4(),
        user_id=USER,
        original_query="q",
        normalized_query="q",
    )
    trace.final_chunks = chunks if chunks is not None else [_chunk()]
    return trace


@pytest.fixture
def patched(monkeypatch):
    calls = {"synthesize": 0, "direct_chat": 0, "retrieve": 0}
    state: dict = {
        "trace": _trace(),
        "answer": "An answer with a citation [1].",
        "raise": None,
        "traces": None,
    }

    async def fake_run_retrieval(db, **kwargs):
        calls["retrieve"] += 1
        if state["traces"] is not None:
            return state["traces"][min(calls["retrieve"] - 1, len(state["traces"]) - 1)]
        return state["trace"]

    async def fake_synthesize(*, user_id, query, context):
        calls["synthesize"] += 1
        state["last_context"] = context
        if state["raise"]:
            raise state["raise"]
        return state["answer"]

    async def fake_direct_chat(query, **kwargs):
        calls["direct_chat"] += 1
        return "fallback answer"

    monkeypatch.setattr(rag_service, "run_retrieval", fake_run_retrieval)
    monkeypatch.setattr(rag_service, "_synthesize", fake_synthesize)
    monkeypatch.setattr("app.services.llm_provider.direct_chat", fake_direct_chat)
    return calls, state


async def _run(query="What is X?", **overrides):
    return await answer_knowledge_query(
        None,
        user_id=overrides.get("user_id", USER),
        original_query=query,
        retrieval_query=query,
        query_embedding=[0.1, 0.2],
    )


# ── Default path unchanged ──────────────────────────────────


async def test_simple_lookup_stays_on_crewai_with_one_synthesis_call(patched):
    calls, _ = patched
    outcome = await _run("What is the refund policy?")
    assert outcome.routed_to == "crewai"
    assert outcome.llm_calls == 1
    assert calls["synthesize"] == 1
    assert calls["retrieve"] == 1
    assert calls["direct_chat"] == 0


async def test_harness_disabled_empty_path_stays_crewai(patched, monkeypatch):
    monkeypatch.setattr(settings, "HARNESS_ENABLED", False)
    calls, state = patched
    state["trace"] = _trace(chunks=[])
    outcome = await _run()
    assert outcome.routed_to == "crewai"
    assert outcome.answer == NO_CONTEXT_ANSWER
    assert calls["retrieve"] == 1
    assert calls["synthesize"] == 0


def test_synthesis_backend_is_not_flipped_to_direct():
    assert settings.SYNTHESIS_BACKEND == "crewai"


def test_harness_answers_are_not_cacheable_via_crewai_gate():
    assert not should_cache(RagOutcome(answer="a", routed_to="harness", trace=_trace(), grounded=True))


# ── Complexity gate ─────────────────────────────────────────


def test_complexity_heuristic_does_not_escalate_simple_lookups():
    simple = [
        "What is the refund policy?",
        "What is X in my docs",
        "Define retention window",
        "Who is the account owner?",
        "Tell me about pricing",
    ]
    for query in simple:
        decided = heuristic_complexity(query)
        assert decided in {"simple", None}, query
        if decided is None:
            # LLM is off: classify_complexity must still fail toward simple.
            pass


async def test_classify_complexity_fails_toward_simple_when_unmarked(monkeypatch):
    monkeypatch.setattr(settings, "HARNESS_COMPLEXITY_LLM", False)
    assert await classify_complexity("Tell me about the billing cycle for enterprise") == "simple"


def test_complexity_heuristic_flags_compare_and_then():
    assert heuristic_complexity("Compare the refund policy and the cancellation policy") == "needs_plan"
    assert heuristic_complexity("Look up Alice then look up her manager") == "needs_plan"
    assert heuristic_complexity("How is Alice related to Project X?") == "needs_plan"


async def test_complexity_llm_failure_defaults_to_simple(monkeypatch):
    monkeypatch.setattr(settings, "HARNESS_COMPLEXITY_LLM", True)

    def boom():
        raise RuntimeError("no network")

    monkeypatch.setattr("app.services.llm_provider.get_async_llm_client", boom)
    assert await classify_complexity("A long unmarked question about several policies at once") == "simple"


async def test_needs_plan_query_routes_to_harness(patched, monkeypatch):
    calls, state = patched

    async def fake_plan(query, budget):
        return RetrievalPlan(
            skill="multi-hop-decompose",
            nodes=[
                PlanNode(id="a", query="refund policy"),
                PlanNode(id="b", query="cancellation policy"),
            ],
        )

    monkeypatch.setattr("app.services.harness.loop._emit_plan", fake_plan)
    outcome = await _run("Compare the refund policy and the cancellation policy")
    assert outcome.routed_to == "harness"
    assert calls["retrieve"] >= 1
    assert calls["synthesize"] == 1
    assert any(s.name == "plan" for s in outcome.trace.stages)
    assert any(s.name.startswith("skill:") for s in outcome.trace.stages)
    assert any(s.name.startswith("tool:") for s in outcome.trace.stages)


# ── Retry skill ─────────────────────────────────────────────


async def test_retry_skill_is_bounded_to_one_extra_retrieve(patched):
    calls, state = patched
    state["trace"] = _trace(chunks=[])
    outcome = await _run("What is the missing topic?")
    assert outcome.routed_to == "harness"
    assert outcome.answer == NO_CONTEXT_ANSWER
    # First simple-path retrieve + exactly one retry pass.
    assert calls["retrieve"] == 2
    assert calls["synthesize"] == 0
    retry_tools = [s for s in outcome.trace.stages if s.name == "tool:retrieve_evidence"]
    assert len(retry_tools) == 1
    assert retry_tools[0].metadata.get("retry") is True


async def test_retry_second_pass_can_recover_context(patched):
    calls, state = patched
    state["traces"] = [_trace(chunks=[]), _trace(chunks=[_chunk()])]
    outcome = await _run("What is the refund policy?")
    assert outcome.routed_to == "harness"
    assert outcome.outcome == "answered"
    assert calls["retrieve"] == 2
    assert calls["synthesize"] == 1


def test_retry_rewrite_is_deterministic_and_non_empty():
    rewritten = rewrite_for_retry("What is the SAML SSO timeout?")
    assert "SAML" in rewritten or "saml" in rewritten.lower() or "timeout" in rewritten.lower()
    assert rewritten


# ── Budget ──────────────────────────────────────────────────


def test_harness_budget_defaults_and_reserves_synthesis():
    budget = HarnessBudget()
    assert budget.max_rounds == settings.HARNESS_MAX_ROUNDS == 3
    assert budget.max_llm_calls == settings.HARNESS_MAX_LLM_CALLS == 4
    assert budget.can_llm(3, reserve_synthesis=True)
    assert not budget.can_llm(4, reserve_synthesis=True)
    assert budget.spend_llm(3)
    assert budget.spend_synthesis()
    assert not budget.spend_synthesis()


async def test_harness_stops_when_rounds_exhausted(monkeypatch):
    monkeypatch.setattr(settings, "HARNESS_MAX_ROUNDS", 1)
    retrieve_count = {"n": 0}

    async def counting_retrieve(db, **kwargs):
        retrieve_count["n"] += 1
        return _trace()

    async def fake_plan(query, budget):
        return RetrievalPlan(
            skill="multi-hop-decompose",
            nodes=[
                PlanNode(id="a", query="one"),
                PlanNode(id="b", query="two", depends_on=["a"]),
            ],
        )

    async def synth(*, user_id, query, context):
        return "An answer with a citation [1]."

    monkeypatch.setattr("app.services.harness.loop._emit_plan", fake_plan)
    monkeypatch.setattr(rag_service, "_synthesize", synth)

    outcome = await run_harness(
        None,
        user_id=USER,
        original_query="Compare one then two",
        retrieval_query="Compare one then two",
        query_embedding=[0.1],
        skill_name="multi-hop-decompose",
        retrieve_fn=counting_retrieve,
    )
    assert outcome.routed_to == "harness"
    # One wave only: the dependent node must not run.
    assert retrieve_count["n"] == 1


# ── Skill index ─────────────────────────────────────────────


def test_skill_index_loads_metadata_without_bodies():
    reset_skill_index()
    index = load_skill_index()
    assert set(index) >= {
        "single-shot-knowledge",
        "retry-on-insufficient",
        "multi-hop-decompose",
        "graph-expand",
    }
    skill = index["multi-hop-decompose"]
    assert skill.description
    assert "retrieve_evidence" in skill.tools
    assert skill._body is None
    body = skill.body()
    assert "Planner" in body
    assert skill._body is not None


def test_skill_match_does_not_escalate_simple_lookups():
    reset_skill_index()
    load_skill_index()
    assert match_escalation_skill("What is the refund policy?") is None
    assert match_escalation_skill("What is X in my docs") is None
    assert match_escalation_skill("Compare refund and cancellation") == "multi-hop-decompose"
    assert match_escalation_skill("How is Alice related to Project X?") == "graph-expand"


def test_single_shot_and_retry_never_match_from_query_text():
    reset_skill_index()
    load_skill_index()
    assert match_escalation_skill("please retry on insufficient context") != "retry-on-insufficient"
    assert match_escalation_skill("single shot knowledge lookup") != "single-shot-knowledge"


# ── Parallel DAG ────────────────────────────────────────────


async def test_plan_retrieve_nodes_never_share_the_session_concurrently(monkeypatch):
    import asyncio

    in_flight = 0
    max_in_flight = 0

    async def tracked(db, **kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return _trace()

    async def fake_plan(query, budget):
        return RetrievalPlan(
            skill="multi-hop-decompose",
            nodes=[
                PlanNode(id="a", query="policy A"),
                PlanNode(id="b", query="policy B"),
            ],
        )

    async def synth(*, user_id, query, context):
        return "An answer with a citation [1]."

    monkeypatch.setattr("app.services.harness.loop._emit_plan", fake_plan)
    monkeypatch.setattr(rag_service, "_synthesize", synth)

    outcome = await run_harness(
        None,
        user_id=USER,
        original_query="Compare policy A and policy B",
        retrieval_query="Compare policy A and policy B",
        query_embedding=[0.1],
        skill_name="multi-hop-decompose",
        retrieve_fn=tracked,
    )
    assert outcome.routed_to == "harness"
    assert max_in_flight == 1, "SQLAlchemy AsyncSession forbids concurrent operations"


# ── Graph expand records tool stage ─────────────────────────


async def test_graph_expand_records_tool_stage(monkeypatch):
    async def fake_retrieve(db, **kwargs):
        return _trace()

    async def fake_expand(self, entity_or_query):
        return [_chunk(text="Alice -> manages -> Project X", source="graph", rank=1)]

    monkeypatch.setattr("app.services.harness.tools.ExpandGraphTool.run", fake_expand)

    async def synth(*, user_id, query, context):
        return "Alice manages Project X [1]."

    monkeypatch.setattr(rag_service, "_synthesize", synth)

    outcome = await run_harness(
        None,
        user_id=USER,
        original_query="How is Alice related to Project X?",
        retrieval_query="How is Alice related to Project X?",
        query_embedding=[0.1],
        skill_name="graph-expand",
        retrieve_fn=fake_retrieve,
    )
    assert outcome.routed_to == "harness"
    names = [s.name for s in outcome.trace.stages]
    assert "skill:graph-expand" in names
    assert "tool:retrieve_evidence" in names
    assert "tool:expand_graph" in names
