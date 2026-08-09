"""Model-usage capture and cost-estimate tests."""

from decimal import Decimal
from types import SimpleNamespace

from app.services.usage import collect_model_usage, record_embedding_usage, record_usage


def test_openai_usage_is_recorded_with_a_transparent_estimate():
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=SimpleNamespace(cached_tokens=20),
    )

    with collect_model_usage() as events:
        record_usage(
            operation="synthesis",
            provider="openai",
            model="gpt-4.1-mini",
            usage=usage,
        )

    assert len(events) == 1
    event = events[0]
    assert event.input_tokens == 100
    assert event.cached_input_tokens == 20
    assert event.output_tokens == 50
    assert event.total_tokens == 150
    assert event.pricing_status == "estimated"
    assert event.estimated_cost_usd == Decimal("0.000114")


def test_usage_stays_visible_when_the_model_is_not_in_the_price_map():
    usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}

    with collect_model_usage() as events:
        record_usage(
            operation="chat_completion",
            provider="openai",
            model="unpriced-model",
            usage=usage,
        )

    assert events[0].total_tokens == 20
    assert events[0].estimated_cost_usd is None
    assert events[0].pricing_status == "unpriced"


def test_embedding_usage_tracks_input_tokens_without_claiming_a_price():
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=42, total_tokens=42))

    with collect_model_usage() as events:
        record_embedding_usage(
            provider="openai",
            model="text-embedding-3-small",
            response=response,
        )

    assert events[0].operation == "embedding"
    assert events[0].input_tokens == 42
    assert events[0].output_tokens == 0
    assert events[0].pricing_status == "unpriced"
