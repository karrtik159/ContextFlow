"""Persistence contracts for concise conversation and usage records."""

import uuid
from decimal import Decimal

import pytest

from app.models.conversation_record import ConversationRun, ModelUsageEvent
from app.services.conversation_records import (
    ConversationConclusion,
    get_usage_summary,
    persist_conversation,
)
from app.services.usage import ModelUsage


class _FakeSession:
    def __init__(self, row=None):
        self.added: list[object] = []
        self.committed = False
        self.row = row

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def add(self, record):
        self.added.append(record)

    async def commit(self):
        self.committed = True

    async def execute(self, statement):
        class _Result:
            def __init__(self, row):
                self._row = row

            def one(self):
                return self._row

        return _Result(self.row)


@pytest.mark.asyncio
async def test_persist_conversation_writes_the_conclusion_and_each_usage_event(monkeypatch):
    session = _FakeSession()
    monkeypatch.setattr("app.core.db.async_session", lambda: session)
    run_id = uuid.uuid4()
    conclusion = ConversationConclusion(
        run_id=run_id,
        user_id="user-1",
        session_id=None,
        retrieval_trace_id=None,
        routed_to="crewai",
        outcome="answered",
        reason="grounded_answer",
        grounded=True,
        latency_ms=42,
        answer_hash="a" * 64,
    )
    usage = ModelUsage(
        operation="synthesis",
        provider="openai",
        model="gpt-4.1-mini",
        input_tokens=100,
        cached_input_tokens=20,
        output_tokens=50,
        total_tokens=150,
        request_count=1,
        estimated_cost_usd=Decimal("0.000114"),
        pricing_status="estimated",
    )

    await persist_conversation(conclusion=conclusion, usage_events=[usage])

    assert session.committed is True
    assert isinstance(session.added[0], ConversationRun)
    assert session.added[0].id == run_id
    assert session.added[0].reason == "grounded_answer"
    assert isinstance(session.added[1], ModelUsageEvent)
    assert session.added[1].conversation_run_id == run_id
    assert session.added[1].estimated_cost_usd == Decimal("0.000114")


@pytest.mark.asyncio
async def test_usage_summary_aggregates_runs_and_marks_unpriced_requests(monkeypatch):
    session = _FakeSession(row=(2, 4, 120, 40, 160, Decimal("0.000114"), 1))
    monkeypatch.setattr("app.core.db.async_session", lambda: session)

    summary = await get_usage_summary(user_id="user-1")

    assert summary.conversation_count == 2
    assert summary.model_requests == 4
    assert summary.input_tokens == 120
    assert summary.output_tokens == 40
    assert summary.total_tokens == 160
    assert summary.estimated_cost_usd == Decimal("0.000114")
    assert summary.unpriced_requests == 1
