"""
Budgeted harness loop and the adaptive entry points.

Default Knowledge Query path (retrieve → fuse → synthesize) is unchanged
when this module returns None from ``try_harness_before_retrieve`` and the
simple retrieve already has context.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.services.harness.budget import HarnessBudget
from app.services.harness.complexity import classify_complexity
from app.services.harness.plan import PlanNode, RetrievalPlan
from app.services.harness.skills import get_skill, match_escalation_skill
from app.services.harness.tools import (
    ExpandGraphTool,
    RetrieveEvidenceTool,
    evidence_summary,
)
from app.services.retrieval.contracts import RetrievalTrace, RetrievedChunk, StageRecord
from app.services.retrieval.rewrite import extract_identifiers
from app.services.retrieval.sufficiency import salient_terms

logger = logging.getLogger(__name__)

RetrieveFn = Callable[..., Awaitable[RetrievalTrace]]


def _empty_trace(*, user_id: str, original_query: str, retrieval_query: str) -> RetrievalTrace:
    return RetrievalTrace(
        trace_id=uuid.uuid4(),
        user_id=user_id,
        original_query=original_query,
        normalized_query=retrieval_query,
    )


def _merge_chunks(existing: list[RetrievedChunk], incoming: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen = {chunk.dedup_key() for chunk in existing}
    merged = list(existing)
    for chunk in incoming:
        key = chunk.dedup_key()
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)
    return [replace(chunk, citation_label=f"[{index}]", rank=index) for index, chunk in enumerate(merged, start=1)]


def _append_stages(target: RetrievalTrace, source: RetrievalTrace | None) -> None:
    if source is None:
        return
    target.stages.extend(source.stages)
    if source.rewritten_query and not target.rewritten_query:
        target.rewritten_query = source.rewritten_query


def rewrite_for_retry(query: str) -> str:
    """Deterministic retry rewrite: identifiers + salient terms. No LLM."""
    identifiers = extract_identifiers(query)
    terms = salient_terms(query)
    parts: list[str] = []
    seen: set[str] = set()
    for token in identifiers + terms:
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(token)
    return " ".join(parts) if parts else query


def _skill_for_needs_plan(query: str, matched: str | None) -> str:
    if matched:
        return matched
    lowered = query.lower()
    if any(token in lowered for token in ("related", "relationship", "connected", "affect")):
        return "graph-expand"
    return "multi-hop-decompose"


async def try_harness_before_retrieve(
    db: AsyncSession,
    *,
    user_id: str,
    original_query: str,
    retrieval_query: str,
    query_embedding: list[float],
    retrieve_fn: RetrieveFn,
) -> Any | None:
    """Run the harness when complexity or a Skill match says so.

    Returns None so the caller keeps today's retrieve → fuse → synthesize path.
    """
    if not settings.HARNESS_ENABLED:
        return None
    complexity = await classify_complexity(original_query)
    matched = match_escalation_skill(original_query)
    if complexity != "needs_plan" and not matched:
        return None
    skill_name = _skill_for_needs_plan(original_query, matched)
    return await run_harness(
        db,
        user_id=user_id,
        original_query=original_query,
        retrieval_query=retrieval_query,
        query_embedding=query_embedding,
        skill_name=skill_name,
        retrieve_fn=retrieve_fn,
    )


async def run_harness(
    db: AsyncSession,
    *,
    user_id: str,
    original_query: str,
    retrieval_query: str,
    query_embedding: list[float],
    skill_name: str,
    retrieve_fn: RetrieveFn,
    initial_trace: RetrievalTrace | None = None,
) -> Any:
    """Execute one Skill under the budget, then the tool-less synthesizer."""
    from app.services.rag_service import NO_CONTEXT_ANSWER, RagOutcome, complete_knowledge_answer

    budget = HarnessBudget()
    skill = get_skill(skill_name)
    if skill is not None:
        budget.max_rounds = min(budget.max_rounds, skill.max_rounds)
        # Progressive disclosure: body is read only now.
        _procedure = skill.body()
        logger.debug("Loaded skill body %s (%d chars)", skill.name, len(_procedure))

    trace = initial_trace or _empty_trace(
        user_id=user_id, original_query=original_query, retrieval_query=retrieval_query
    )
    t0 = time.perf_counter()
    trace.record(
        StageRecord(
            name=f"skill:{skill_name}",
            latency_ms=0,
            input_summary=original_query[:200],
            output_summary="selected",
            metadata={
                "skill": skill_name,
                "description": (skill.description if skill else ""),
                "max_rounds": budget.max_rounds,
            },
        )
    )

    retriever = RetrieveEvidenceTool(
        user_id=user_id,
        db=db,
        original_query=original_query,
        query_embedding=query_embedding,
        retrieve_fn=retrieve_fn,
    )
    expander = ExpandGraphTool(user_id=user_id)

    if skill_name == "retry-on-insufficient":
        await _run_retry(trace, retriever, retrieval_query, budget)
    elif skill_name == "graph-expand":
        await _run_graph_expand(trace, retriever, expander, retrieval_query, budget)
    elif skill_name == "multi-hop-decompose":
        await _run_multihop(trace, retriever, expander, original_query, retrieval_query, budget)
    else:
        await _run_single_shot(trace, retriever, retrieval_query, budget)

    trace.total_latency_ms += int((time.perf_counter() - t0) * 1000)

    if not trace.has_context:
        logger.info("Harness outcome=abstained reason=no_context skill=%s user=%s", skill_name, user_id)
        return RagOutcome(
            answer=NO_CONTEXT_ANSWER,
            routed_to="harness",
            outcome="abstained",
            reason="no_context",
            trace=trace,
            grounded=False,
            llm_calls=budget.llm_calls,
        )

    if not budget.spend_synthesis():
        logger.warning("Harness budget exhausted before synthesis; abstaining")
        return RagOutcome(
            answer=NO_CONTEXT_ANSWER,
            routed_to="harness",
            outcome="abstained",
            reason="harness_budget_exhausted",
            trace=trace,
            grounded=False,
            llm_calls=budget.llm_calls,
        )

    return await complete_knowledge_answer(
        user_id=user_id,
        original_query=original_query,
        trace=trace,
        routed_to="harness",
        prior_llm_calls=budget.llm_calls - 1,
    )


async def _run_single_shot(
    trace: RetrievalTrace,
    retriever: RetrieveEvidenceTool,
    query: str,
    budget: HarnessBudget,
) -> None:
    if not budget.start_round():
        return
    t0 = time.perf_counter()
    result = await retriever.run(query)
    _append_stages(trace, result)
    trace.final_chunks = _merge_chunks(trace.final_chunks, result.final_chunks)
    trace.record(
        StageRecord(
            name="tool:retrieve_evidence",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            input_summary=query[:200],
            output_summary=evidence_summary(result.final_chunks),
            metadata={"count": len(result.final_chunks)},
        )
    )


async def _run_retry(
    trace: RetrievalTrace,
    retriever: RetrieveEvidenceTool,
    query: str,
    budget: HarnessBudget,
) -> None:
    """One rewrite + one extra Evidence Engine pass. Hard-bounded."""
    if not budget.start_round():
        return
    rewritten = rewrite_for_retry(query)
    t0 = time.perf_counter()
    result = await retriever.run(rewritten)
    _append_stages(trace, result)
    trace.final_chunks = _merge_chunks(trace.final_chunks, result.final_chunks)
    if rewritten != query:
        trace.rewritten_query = rewritten
    trace.record(
        StageRecord(
            name="tool:retrieve_evidence",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            input_summary=rewritten[:200],
            output_summary=evidence_summary(result.final_chunks),
            metadata={"retry": True, "rewritten": rewritten != query, "count": len(result.final_chunks)},
        )
    )


async def _run_graph_expand(
    trace: RetrievalTrace,
    retriever: RetrieveEvidenceTool,
    expander: ExpandGraphTool,
    query: str,
    budget: HarnessBudget,
) -> None:
    if budget.start_round():
        t0 = time.perf_counter()
        result = await retriever.run(query)
        _append_stages(trace, result)
        trace.final_chunks = _merge_chunks(trace.final_chunks, result.final_chunks)
        trace.record(
            StageRecord(
                name="tool:retrieve_evidence",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                input_summary=query[:200],
                output_summary=evidence_summary(result.final_chunks),
                metadata={"count": len(result.final_chunks)},
            )
        )
    if budget.start_round():
        t0 = time.perf_counter()
        extra = await expander.run(query)
        trace.final_chunks = _merge_chunks(trace.final_chunks, extra)
        trace.record(
            StageRecord(
                name="tool:expand_graph",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                input_summary=query[:200],
                output_summary=evidence_summary(extra),
                metadata={"count": len(extra)},
            )
        )


async def _run_multihop(
    trace: RetrievalTrace,
    retriever: RetrieveEvidenceTool,
    expander: ExpandGraphTool,
    original_query: str,
    retrieval_query: str,
    budget: HarnessBudget,
) -> None:
    plan = await _emit_plan(original_query, budget)
    t0 = time.perf_counter()
    trace.record(
        StageRecord(
            name="plan",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            input_summary=original_query[:200],
            output_summary=f"{len(plan.nodes)} nodes skill={plan.skill}",
            metadata={
                "skill": plan.skill,
                "nodes": [n.model_dump() for n in plan.nodes],
                "rationale": plan.rationale,
            },
        )
    )
    if not plan.nodes:
        await _run_single_shot(trace, retriever, retrieval_query, budget)
        return

    completed: set[str] = set()
    summaries: dict[str, str] = {}
    while budget.can_round():
        ready = plan.ready(completed)
        if not ready:
            break
        if not budget.start_round():
            break

        async def _exec(node: PlanNode) -> tuple[PlanNode, list[RetrievedChunk], RetrievalTrace | None]:
            query = node.query
            if node.depends_on:
                parent = "; ".join(summaries[d] for d in node.depends_on if d in summaries)
                if parent:
                    query = f"{node.query} (prior evidence: {parent})"
            if node.tool == "expand_graph":
                chunks = await expander.run(query)
                return node, chunks, None
            result = await retriever.run(query)
            return node, result.final_chunks, result

        # Retrieval nodes share the request AsyncSession, which forbids concurrent use
        # (pipeline.py runs its DB arms serially for the same reason); graph expansion does not touch it.
        graph = asyncio.gather(*[_exec(node) for node in ready if node.tool == "expand_graph"])
        results = [await _exec(node) for node in ready if node.tool != "expand_graph"]
        results += await graph
        for node, chunks, child_trace in results:
            _append_stages(trace, child_trace)
            trace.final_chunks = _merge_chunks(trace.final_chunks, chunks)
            summaries[node.id] = evidence_summary(chunks)
            completed.add(node.id)
            tool_name = node.tool
            trace.record(
                StageRecord(
                    name=f"tool:{tool_name}",
                    latency_ms=0,
                    input_summary=node.query[:200],
                    output_summary=summaries[node.id],
                    metadata={"node": node.id, "depends_on": node.depends_on, "count": len(chunks)},
                )
            )


async def _emit_plan(query: str, budget: HarnessBudget) -> RetrievalPlan:
    """Planner: structured DAG. Does not write the Answer. No user_id in the prompt."""
    fallback = RetrievalPlan(
        skill="multi-hop-decompose",
        nodes=[PlanNode(id="q0", query=query, tool="retrieve_evidence")],
        rationale="fallback: single Evidence Engine pass",
    )
    if not budget.can_llm(1, reserve_synthesis=True):
        return fallback
    if not budget.spend_llm(1, reserve_synthesis=True):
        return fallback

    from app.services.llm_provider import _get_model_name, get_async_llm_client

    catalog = []
    for name in ("multi-hop-decompose", "graph-expand", "retry-on-insufficient"):
        skill = get_skill(name)
        if skill:
            catalog.append(f"- {skill.name}: {skill.description}")
    schema_hint = (
        '{"skill": "multi-hop-decompose", "rationale": "...", '
        '"nodes": [{"id": "q0", "query": "...", "depends_on": [], '
        '"tool": "retrieve_evidence"}]}'
    )
    try:
        client = get_async_llm_client()
        response = await client.chat.completions.create(
            model=settings.CLASSIFIER_MODEL or _get_model_name(),
            temperature=0,
            max_tokens=400,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a retrieval planner. Emit ONLY a JSON object matching "
                        f"this shape: {schema_hint}\n"
                        "Independent nodes run in parallel. Dependent nodes may cite "
                        "parent node ids in depends_on. Do not write the user-facing "
                        "Answer. Do not invent tenant identifiers. At most 4 nodes.\n"
                        "Available skills:\n" + "\n".join(catalog)
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        from app.services.usage import record_response_usage

        record_response_usage(
            operation="harness_plan",
            provider=settings.LLM_PROVIDER,
            model=settings.CLASSIFIER_MODEL or _get_model_name(),
            response=response,
        )
        raw = (response.choices[0].message.content or "").strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        plan = RetrievalPlan.model_validate(data)
        if not plan.nodes:
            return fallback
        return plan
    except Exception as exc:
        logger.warning("Planner failed, falling back to a single retrieve: %s", exc)
        return fallback
