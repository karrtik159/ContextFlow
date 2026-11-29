"""External Retrieval Plan — a DAG, not a ReAct transcript."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PlanTool = Literal["retrieve_evidence", "expand_graph", "read_document"]


class PlanNode(BaseModel):
    """One evidence-gathering step.

    Independent nodes (empty `depends_on`) run in parallel. Dependent nodes
    see parent *summaries* (counts, labels, scores) — never raw Chunk text.
    """

    id: str
    query: str
    depends_on: list[str] = Field(default_factory=list)
    tool: PlanTool = "retrieve_evidence"


class RetrievalPlan(BaseModel):
    """Planner output. The Planner does not write the Answer."""

    skill: str
    nodes: list[PlanNode] = Field(default_factory=list)
    rationale: str = ""

    def ready(self, completed: set[str]) -> list[PlanNode]:
        return [n for n in self.nodes if n.id not in completed and set(n.depends_on) <= completed]
