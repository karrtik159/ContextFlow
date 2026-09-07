"""Hard spend caps for the Agent Harness. Exceeding them stops the loop."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import settings


@dataclass
class HarnessBudget:
    """Round and LLM-call counters. Synthesis is reserved, not optional.

    `HARNESS_MAX_LLM_CALLS` includes the tool-less synthesizer. Planner /
    decompose / complexity-LLM calls must leave that last slot free or the
    loop synthesizes with whatever Evidence it already has.
    """

    max_rounds: int = 0
    max_llm_calls: int = 0
    rounds: int = 0
    llm_calls: int = 0

    def __post_init__(self) -> None:
        if not self.max_rounds:
            self.max_rounds = settings.HARNESS_MAX_ROUNDS
        if not self.max_llm_calls:
            self.max_llm_calls = settings.HARNESS_MAX_LLM_CALLS

    def can_round(self) -> bool:
        return self.rounds < self.max_rounds

    def start_round(self) -> bool:
        if not self.can_round():
            return False
        self.rounds += 1
        return True

    def remaining_llm(self, *, reserve_synthesis: bool = True) -> int:
        reserved = 1 if reserve_synthesis else 0
        return max(0, self.max_llm_calls - self.llm_calls - reserved)

    def can_llm(self, n: int = 1, *, reserve_synthesis: bool = True) -> bool:
        return self.remaining_llm(reserve_synthesis=reserve_synthesis) >= n

    def spend_llm(self, n: int = 1, *, reserve_synthesis: bool = True) -> bool:
        if not self.can_llm(n, reserve_synthesis=reserve_synthesis):
            return False
        self.llm_calls += n
        return True

    def spend_synthesis(self) -> bool:
        """Consume the reserved synthesis slot. Fails if the cap is already full."""
        if self.llm_calls >= self.max_llm_calls:
            return False
        self.llm_calls += 1
        return True
