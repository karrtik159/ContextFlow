"""
Complexity gate — simple vs needs_plan, after intent already chose Knowledge Query.

Heuristic first, same shape as `classify_intent`. Optional LLM fallback is
off by default and fails toward `simple` so unmarked lookups do not enter
the harness and burn spend.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from app.core.config import settings

logger = logging.getLogger(__name__)

Complexity = Literal["simple", "needs_plan"]

# Clear multi-hop / compare / relational signals. Conservative on purpose:
# a false `needs_plan` spends planner + retrieve budget; a false `simple`
# still answers via the Evidence Engine.
_PLAN_MARKERS = (
    re.compile(r"\bcompare\b", re.I),
    re.compile(r"\bversus\b", re.I),
    re.compile(r"\b vs\.?\b", re.I),
    re.compile(r"\bdifference between\b", re.I),
    re.compile(r"\bboth\b.+\band\b", re.I),
    re.compile(r"\bthen\b", re.I),
    re.compile(r"\bafter (?:that|which)\b", re.I),
    re.compile(r"\bfollowed by\b", re.I),
    re.compile(r"\brelated to\b", re.I),
    re.compile(r"\brelationship\b", re.I),
    re.compile(r"\bconnected to\b", re.I),
    re.compile(r"\bhow does\b.+\baffect\b", re.I),
    re.compile(r"\bdepend(?:s|ed)? on\b", re.I),
)

_LOOKUP_PREFIXES = (
    "what is",
    "what's",
    "whats",
    "what are",
    "define ",
    "who is",
    "when is",
    "where is",
    "where are",
)


def _has_plan_markers(query: str) -> bool:
    return any(pattern.search(query) for pattern in _PLAN_MARKERS)


def _is_obvious_lookup(query: str) -> bool:
    if _has_plan_markers(query):
        return False
    lowered = query.lower().strip()
    if any(lowered.startswith(prefix) for prefix in _LOOKUP_PREFIXES):
        return True
    words = lowered.split()
    return len(words) <= 8 and " and " not in lowered


def heuristic_complexity(query: str) -> Complexity | None:
    """Layer 1. Returns None when the heuristic will not decide."""
    stripped = query.strip()
    if not stripped:
        return "simple"
    if _has_plan_markers(stripped):
        return "needs_plan"
    if _is_obvious_lookup(stripped):
        return "simple"
    return None


async def classify_complexity(query: str) -> Complexity:
    """simple | needs_plan. Fails toward simple.

    Called only after `classify_intent` has already chosen Knowledge Query.
    """
    decided = heuristic_complexity(query)
    if decided is not None:
        logger.info("Complexity decision=%s source=heuristic", decided)
        return decided

    if not settings.HARNESS_COMPLEXITY_LLM:
        logger.info("Complexity decision=simple source=heuristic_default")
        return "simple"

    try:
        from app.services.llm_provider import _get_model_name, get_async_llm_client

        client = get_async_llm_client()
        model = settings.CLASSIFIER_MODEL or _get_model_name()
        response = await client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=10,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You classify Knowledge Query complexity. "
                        "Reply with EXACTLY one word: SIMPLE or PLAN.\n"
                        "Say SIMPLE for a factual lookup, single entity, or "
                        "'what is X in my docs'.\n"
                        "Say PLAN for multi-hop (A then B), comparing two "
                        "Documents, or following relationships."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        from app.services.usage import record_response_usage

        record_response_usage(
            operation="complexity_classification",
            provider=settings.LLM_PROVIDER,
            model=model,
            response=response,
        )
        answer = (response.choices[0].message.content or "").strip().upper()
        if answer == "PLAN":
            logger.info("Complexity decision=needs_plan source=model")
            return "needs_plan"
        if answer == "SIMPLE":
            logger.info("Complexity decision=simple source=model")
            return "simple"
        logger.warning(
            "Complexity classifier returned unexpected output %r, defaulting to simple",
            answer,
        )
        return "simple"
    except Exception as exc:
        logger.warning("Complexity classification failed (%s), defaulting to simple", exc)
        return "simple"
