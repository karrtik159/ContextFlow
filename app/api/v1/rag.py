"""RAG endpoint with explicit request conclusions and usage tracking."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import DBSession, OptionalUser, is_valid_rag_service_request, resolve_rag_user_id
from app.core.config import settings
from app.core.metrics import increment
from app.core.rate_limit import check_rate_limit
from app.services.usage import ModelUsage, collect_model_usage, record_usage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["RAG"])


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="The user's question.")
    user_id: str | None = Field(default=None, description="Optional user ID for personalized context.")
    session_id: uuid.UUID | None = Field(default=None, description="Optional conversation session for tracking.")
    stream: bool = Field(default=False, description="Stream simple-chat responses.")


class Citation(BaseModel):
    label: str
    source: str
    chunk_id: uuid.UUID | None = None
    document_id: uuid.UUID | None = None
    heading_path: str | None = None
    score: float


class RAGQueryResponse(BaseModel):
    answer: str
    query: str
    user_id: str | None = None
    routed_to: str
    outcome: str
    reason: str
    grounded: bool
    run_id: uuid.UUID | None = None
    trace_id: uuid.UUID | None = None
    citations: list[Citation] = Field(default_factory=list)


class UsageSummaryResponse(BaseModel):
    conversation_count: int
    model_requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    unpriced_requests: int


def _memory_worthy(query: str, answer: str) -> bool:
    return (
        len(query.strip()) >= settings.MEMORY_MIN_QUERY_CHARS
        and len(answer.strip()) >= settings.MEMORY_MIN_ANSWER_CHARS
    )


def _answer_hash(answer: str) -> str:
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


async def _resolve_session_id(db: Any, *, session_id: uuid.UUID | None, user_id: str) -> uuid.UUID | None:
    if session_id is None:
        return None

    from app.models.chat_session import ChatSession

    session = await db.get(ChatSession, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    if str(session.user_id) != str(user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Chat session belongs to another user.")
    return session.id


async def _process_memory_background(
    *, query: str, answer: str, user_id: str, run_id: uuid.UUID
) -> None:
    """Update long-term memory and append its measured usage to the source run."""
    from agents.crews.memory_crew import MemoryCrew
    from app.services.conversation_records import append_usage

    transcript = f"User: {query}\nAssistant: {answer}"
    started_at = time.perf_counter()

    def _kickoff():
        crew = MemoryCrew(user_id=user_id).crew()
        result = crew.kickoff(inputs={"transcript": transcript})
        usage = getattr(crew, "usage_metrics", None) or getattr(crew, "token_usage", None)
        return result, usage

    try:
        with collect_model_usage() as usage_events:
            _result, usage = await asyncio.to_thread(_kickoff)
            record_usage(
                operation="memory_update",
                provider=settings.LLM_PROVIDER,
                model=settings.LLM_MODEL,
                usage=usage,
            )
        await append_usage(run_id=run_id, usage_events=usage_events)
        logger.info("Memory outcome=updated run=%s latency_ms=%d", run_id, _elapsed_ms(started_at))
    except Exception:
        logger.exception("Memory outcome=failed run=%s latency_ms=%d", run_id, _elapsed_ms(started_at))


def _schedule_memory(
    background_tasks: BackgroundTasks,
    *,
    query: str,
    answer: str,
    user_id: str,
    run_id: uuid.UUID,
) -> None:
    if not _memory_worthy(query, answer):
        increment("memory_crew.skipped_trivial")
        return
    increment("memory_crew.scheduled")
    background_tasks.add_task(
        _process_memory_background,
        query=query,
        answer=answer,
        user_id=user_id,
        run_id=run_id,
    )


def _elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def _queue_response_record(
    *,
    background_tasks: BackgroundTasks,
    usage_events: list[ModelUsage],
    started_at: float,
    user_id: str,
    session_id: uuid.UUID | None,
    routed_to: str,
    outcome: str,
    reason: str,
    grounded: bool,
    answer: str,
    trace: Any = None,
) -> uuid.UUID:
    from app.services.conversation_records import ConversationConclusion, persist_conversation

    run_id = uuid.uuid4()
    conclusion = ConversationConclusion(
        run_id=run_id,
        user_id=user_id,
        session_id=session_id,
        retrieval_trace_id=trace.trace_id if trace else None,
        routed_to=routed_to,
        outcome=outcome,
        reason=reason,
        grounded=grounded,
        latency_ms=_elapsed_ms(started_at),
        answer_hash=_answer_hash(answer),
    )
    background_tasks.add_task(
        persist_conversation,
        conclusion=conclusion,
        usage_events=list(usage_events),
    )
    return run_id


def _response(
    *,
    background_tasks: BackgroundTasks,
    usage_events: list[ModelUsage],
    started_at: float,
    user_id: str,
    session_id: uuid.UUID | None,
    query: str,
    answer: str,
    routed_to: str,
    outcome: str,
    reason: str,
    grounded: bool,
    trace: Any = None,
    schedule_memory: bool = False,
) -> RAGQueryResponse:
    run_id = _queue_response_record(
        background_tasks=background_tasks,
        usage_events=usage_events,
        started_at=started_at,
        user_id=user_id,
        session_id=session_id,
        routed_to=routed_to,
        outcome=outcome,
        reason=reason,
        grounded=grounded,
        answer=answer,
        trace=trace,
    )
    if schedule_memory:
        _schedule_memory(
            background_tasks,
            query=query,
            answer=answer,
            user_id=user_id,
            run_id=run_id,
        )

    citations = [
        Citation(
            label=chunk.citation_label,
            source=chunk.source,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            heading_path=chunk.heading_path,
            score=chunk.score,
        )
        for chunk in (trace.final_chunks if trace else [])
    ]
    return RAGQueryResponse(
        answer=answer,
        query=query,
        user_id=user_id,
        routed_to=routed_to,
        outcome=outcome,
        reason=reason,
        grounded=grounded,
        run_id=run_id,
        trace_id=trace.trace_id if trace else None,
        citations=citations,
    )


@router.post("/query", response_model=RAGQueryResponse, summary="Ask a question with route and cost tracking")
async def rag_query(
    request: RAGQueryRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    db: DBSession,
    user: OptionalUser = None,
):
    """Route a query once, then persist the decisive result and measured model usage."""
    from app.services.corpus import get_corpus_epoch_safe
    from app.services.embeddings import embed_text_async_safe
    from app.services.llm_provider import classify_intent, direct_chat, stream_direct_chat
    from app.services.query_normalizer import normalize_for_cache_key, normalize_for_retrieval
    from app.services.rag_service import answer_knowledge_query
    from app.services.semantic_cache import get_cached_response, populate_semantic_cache
    from app.services.trace_store import persist_trace

    service_request = is_valid_rag_service_request(http_request)
    user_id = resolve_rag_user_id(
        request_user_id=request.user_id,
        user=user,
        is_service_request=service_request,
    )
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication or an internal service token is required for RAG queries.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    started_at = time.perf_counter()
    session_id = await _resolve_session_id(db, session_id=request.session_id, user_id=user_id)
    check_rate_limit(f"rag:{user_id}")
    increment("rag.requests")

    cache_key_query = normalize_for_cache_key(request.query)
    retrieval_query = normalize_for_retrieval(request.query)

    with collect_model_usage() as usage_events:
        needs_rag = await classify_intent(request.query)

        if not needs_rag and request.stream:
            async def stream_response():
                with collect_model_usage(usage_events):
                    chunks: list[str] = []
                    async for chunk in stream_direct_chat(request.query):
                        chunks.append(chunk)
                        yield chunk
                    _response(
                        background_tasks=background_tasks,
                        usage_events=usage_events,
                        started_at=started_at,
                        user_id=user_id,
                        session_id=session_id,
                        query=request.query,
                        answer="".join(chunks),
                        routed_to="direct",
                        outcome="answered",
                        reason="chat",
                        grounded=False,
                        schedule_memory=True,
                    )

            return StreamingResponse(stream_response(), media_type="text/plain")

        if not needs_rag:
            answer = await direct_chat(request.query)
            increment("rag.routed.direct")
            return _response(
                background_tasks=background_tasks,
                usage_events=usage_events,
                started_at=started_at,
                user_id=user_id,
                session_id=session_id,
                query=request.query,
                answer=answer,
                routed_to="direct",
                outcome="answered",
                reason="chat",
                grounded=False,
                schedule_memory=True,
            )

        corpus_epoch = await get_corpus_epoch_safe(db, user_id)
        query_embedding = await embed_text_async_safe(retrieval_query)
        if query_embedding:
            cached_answer = await get_cached_response(
                normalized_query=cache_key_query,
                embedding=query_embedding,
                user_id=user_id,
                corpus_epoch=corpus_epoch,
            )
            if cached_answer:
                increment("rag.routed.cache")
                return _response(
                    background_tasks=background_tasks,
                    usage_events=usage_events,
                    started_at=started_at,
                    user_id=user_id,
                    session_id=session_id,
                    query=request.query,
                    answer=cached_answer,
                    routed_to="cache",
                    outcome="cached",
                    reason="semantic_cache_hit",
                    grounded=True,
                )

        if not query_embedding:
            answer = await direct_chat(request.query)
            increment("rag.routed.direct_fallback")
            return _response(
                background_tasks=background_tasks,
                usage_events=usage_events,
                started_at=started_at,
                user_id=user_id,
                session_id=session_id,
                query=request.query,
                answer=answer,
                routed_to="direct_fallback",
                outcome="degraded",
                reason="embedding_unavailable",
                grounded=False,
            )

        outcome = await answer_knowledge_query(
            db,
            user_id=user_id,
            original_query=request.query,
            retrieval_query=retrieval_query,
            query_embedding=query_embedding,
        )
        increment(f"rag.routed.{outcome.routed_to}")
        if outcome.cacheable:
            background_tasks.add_task(
                populate_semantic_cache,
                normalized_query=cache_key_query,
                embedding=query_embedding,
                answer=outcome.answer,
                user_id=user_id,
                session_id=session_id,
                corpus_epoch=corpus_epoch,
            )
        if outcome.trace is not None:
            background_tasks.add_task(
                persist_trace,
                trace=outcome.trace,
                routed_to=outcome.routed_to,
                answer_hash=outcome.answer_hash,
            )
        return _response(
            background_tasks=background_tasks,
            usage_events=usage_events,
            started_at=started_at,
            user_id=user_id,
            session_id=session_id,
            query=request.query,
            answer=outcome.answer,
            routed_to=outcome.routed_to,
            outcome=outcome.outcome,
            reason=outcome.reason,
            grounded=outcome.grounded,
            trace=outcome.trace,
            schedule_memory=True,
        )


@router.get("/usage", response_model=UsageSummaryResponse, summary="View token and estimated-cost totals")
async def rag_usage(
    http_request: Request,
    db: DBSession,
    user: OptionalUser = None,
    user_id: str | None = Query(default=None),
    session_id: uuid.UUID | None = Query(default=None),
):
    """Return persisted usage for the authenticated tenant or one verified session."""
    from app.services.conversation_records import get_usage_summary

    resolved_user_id = resolve_rag_user_id(
        request_user_id=user_id,
        user=user,
        is_service_request=is_valid_rag_service_request(http_request),
    )
    if resolved_user_id is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication is required.")

    resolved_session_id = await _resolve_session_id(db, session_id=session_id, user_id=resolved_user_id)
    summary = await get_usage_summary(user_id=resolved_user_id, session_id=resolved_session_id)
    return UsageSummaryResponse(
        conversation_count=summary.conversation_count,
        model_requests=summary.model_requests,
        input_tokens=summary.input_tokens,
        output_tokens=summary.output_tokens,
        total_tokens=summary.total_tokens,
        estimated_cost_usd=float(summary.estimated_cost_usd),
        unpriced_requests=summary.unpriced_requests,
    )
