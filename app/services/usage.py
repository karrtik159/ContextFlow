"""Request-scoped model usage capture and transparent cost estimates."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.core.config import settings

_usage_events: ContextVar[list[ModelUsage] | None] = ContextVar("model_usage_events", default=None)
_MILLION = Decimal("1000000")


@dataclass(frozen=True)
class ModelUsage:
    operation: str
    provider: str
    model: str
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    request_count: int
    estimated_cost_usd: Decimal | None
    pricing_status: str


@contextmanager
def collect_model_usage(events: list[ModelUsage] | None = None) -> Iterator[list[ModelUsage]]:
    """Collect provider usage for one request, including work in ``to_thread``."""
    collected = events if events is not None else []
    token = _usage_events.set(collected)
    try:
        yield collected
    finally:
        _usage_events.reset(token)


def record_response_usage(*, operation: str, provider: str, model: str, response: Any) -> None:
    """Capture token counts from an OpenAI-compatible response when supplied."""
    record_usage(
        operation=operation,
        provider=provider,
        model=model,
        usage=getattr(response, "usage", None),
    )


def record_embedding_usage(*, provider: str, model: str, response: Any) -> None:
    """Capture embedding usage, whose API reports input tokens only."""
    usage = getattr(response, "usage", None)
    input_tokens = _usage_value(usage, "prompt_tokens") or _usage_value(usage, "total_tokens")
    events = _usage_events.get()
    if events is None or not settings.USAGE_TRACKING_ENABLED:
        return

    estimated_cost_usd = _estimate_cost(
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        cached_input_tokens=0,
        output_tokens=0,
    )
    events.append(
        ModelUsage(
            operation="embedding",
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=0,
            output_tokens=0,
            total_tokens=input_tokens,
            request_count=1,
            estimated_cost_usd=estimated_cost_usd,
            pricing_status=_pricing_status(input_tokens, 0, estimated_cost_usd),
        )
    )


def record_usage(*, operation: str, provider: str, model: str, usage: Any) -> None:
    """Append a provider-reported usage event to the active request, if any."""
    events = _usage_events.get()
    if events is None or not settings.USAGE_TRACKING_ENABLED:
        return

    input_tokens = _usage_value(usage, "prompt_tokens")
    cached_input_tokens = _nested_usage_value(usage, "prompt_tokens_details", "cached_tokens")
    output_tokens = _usage_value(usage, "completion_tokens")
    total_tokens = _usage_value(usage, "total_tokens")
    request_count = _usage_value(usage, "successful_requests") or 1

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    estimated_cost_usd = _estimate_cost(
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
    )
    pricing_status = _pricing_status(input_tokens, output_tokens, estimated_cost_usd)
    events.append(
        ModelUsage(
            operation=operation,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            request_count=request_count,
            estimated_cost_usd=estimated_cost_usd,
            pricing_status=pricing_status,
        )
    )


def _usage_value(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    return int(value) if value is not None else None


def _nested_usage_value(usage: Any, parent: str, name: str) -> int | None:
    nested = getattr(usage, parent, None)
    if nested is None and isinstance(usage, dict):
        nested = usage.get(parent)
    return _usage_value(nested, name) if nested is not None else None


def _estimate_cost(
    *,
    provider: str,
    model: str,
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
) -> Decimal | None:
    if provider != "openai" or input_tokens is None or output_tokens is None:
        return None

    rates = settings.USAGE_OPENAI_MODEL_PRICES.get(model)
    if rates is None:
        return None

    cached = min(cached_input_tokens or 0, input_tokens)
    uncached = input_tokens - cached
    return (
        Decimal(uncached) * rates["input"]
        + Decimal(cached) * rates["cached_input"]
        + Decimal(output_tokens) * rates["output"]
    ) / _MILLION


def _pricing_status(
    input_tokens: int | None,
    output_tokens: int | None,
    estimated_cost_usd: Decimal | None,
) -> str:
    if input_tokens is None or output_tokens is None:
        return "usage_unavailable"
    if estimated_cost_usd is None:
        return "unpriced"
    return "estimated"
