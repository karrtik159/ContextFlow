"""Persist concise conversation conclusions and their model-usage evidence."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import case, distinct, func, select

from app.models.conversation_record import ConversationRun, ModelUsageEvent
from app.services.usage import ModelUsage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConversationConclusion:
    run_id: uuid.UUID
    user_id: str
    session_id: uuid.UUID | None
    retrieval_trace_id: uuid.UUID | None
    routed_to: str
    outcome: str
    reason: str
    grounded: bool
    latency_ms: int
    answer_hash: str | None


@dataclass(frozen=True)
class UsageSummary:
    conversation_count: int
    model_requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: Decimal
    unpriced_requests: int


async def persist_conversation(
    *, conclusion: ConversationConclusion, usage_events: list[ModelUsage]
) -> None:
    """Write a complete request conclusion and its usage in one transaction."""
    from app.core.db import async_session

    try:
        async with async_session() as db:
            db.add(
                ConversationRun(
                    id=conclusion.run_id,
                    user_id=conclusion.user_id,
                    session_id=conclusion.session_id,
                    retrieval_trace_id=conclusion.retrieval_trace_id,
                    routed_to=conclusion.routed_to,
                    outcome=conclusion.outcome,
                    reason=conclusion.reason,
                    grounded=conclusion.grounded,
                    latency_ms=conclusion.latency_ms,
                    answer_hash=conclusion.answer_hash,
                )
            )
            _add_usage_events(db, conclusion.run_id, usage_events)
            await db.commit()
        logger.info(
            "Conversation conclusion run=%s route=%s outcome=%s reason=%s grounded=%s latency_ms=%d model_events=%d",
            conclusion.run_id,
            conclusion.routed_to,
            conclusion.outcome,
            conclusion.reason,
            conclusion.grounded,
            conclusion.latency_ms,
            len(usage_events),
        )
    except Exception:
        logger.exception("Failed to persist conversation run %s", conclusion.run_id)


async def append_usage(*, run_id: uuid.UUID, usage_events: list[ModelUsage]) -> None:
    """Attach background-agent usage to a previously persisted run."""
    if not usage_events:
        return

    from app.core.db import async_session

    try:
        async with async_session() as db:
            _add_usage_events(db, run_id, usage_events)
            await db.commit()
    except Exception:
        logger.exception("Failed to persist usage for conversation run %s", run_id)


async def get_usage_summary(*, user_id: str, session_id: uuid.UUID | None = None) -> UsageSummary:
    """Return cost and token totals for one tenant, optionally one conversation."""
    from app.core.db import async_session

    filters = [ConversationRun.user_id == user_id]
    if session_id is not None:
        filters.append(ConversationRun.session_id == session_id)

    unpriced = case(
        (ModelUsageEvent.pricing_status != "estimated", ModelUsageEvent.request_count), else_=0
    )
    statement = (
        select(
            func.count(distinct(ConversationRun.id)),
            func.coalesce(func.sum(ModelUsageEvent.request_count), 0),
            func.coalesce(func.sum(ModelUsageEvent.input_tokens), 0),
            func.coalesce(func.sum(ModelUsageEvent.output_tokens), 0),
            func.coalesce(func.sum(ModelUsageEvent.total_tokens), 0),
            func.coalesce(func.sum(ModelUsageEvent.estimated_cost_usd), 0),
            func.coalesce(func.sum(unpriced), 0),
        )
        .select_from(ConversationRun)
        .outerjoin(ModelUsageEvent)
        .where(*filters)
    )
    async with async_session() as db:
        row = (await db.execute(statement)).one()

    return UsageSummary(
        conversation_count=int(row[0]),
        model_requests=int(row[1]),
        input_tokens=int(row[2]),
        output_tokens=int(row[3]),
        total_tokens=int(row[4]),
        estimated_cost_usd=Decimal(row[5]),
        unpriced_requests=int(row[6]),
    )


def _add_usage_events(db, run_id: uuid.UUID, usage_events: list[ModelUsage]) -> None:
    for usage in usage_events:
        db.add(
            ModelUsageEvent(
                conversation_run_id=run_id,
                operation=usage.operation,
                provider=usage.provider,
                model=usage.model,
                input_tokens=usage.input_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                request_count=usage.request_count,
                estimated_cost_usd=usage.estimated_cost_usd,
                pricing_status=usage.pricing_status,
            )
        )
