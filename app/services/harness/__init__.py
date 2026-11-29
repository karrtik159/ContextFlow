"""
Adaptive Agent Harness — budgeted loop over Skills and tenant-bound Tools.

The default Knowledge Query path is still retrieve → fuse → synthesize. This
package runs only when the complexity gate says `needs_plan`, a Skill matches,
or the Evidence Engine returns empty / sufficiency-abstains (retry-on-insufficient).

This is not CrewAI, not LangGraph, and not developer `.agents/skills/`. Product
Skills live under `agents/harness/skills/`. The synthesizer stays tool-less.

Measurement gate (documented, not executed here):
    Do not widen harness triggers to "every Knowledge Query" until
    `scripts/run_retrieval_eval.py` shows no recall@k / nDCG regression on
    simple lookups and a labelled multi-hop slice beats the simple path.
    Do not flip SYNTHESIS_BACKEND to `direct` in this change — that remains
    the Phase 9 RAGAS parity gate. MemoryCrew stays on CrewAI.
"""

from app.services.harness.budget import HarnessBudget
from app.services.harness.complexity import classify_complexity, heuristic_complexity
from app.services.harness.loop import run_harness, try_harness_before_retrieve
from app.services.harness.plan import PlanNode, RetrievalPlan
from app.services.harness.skills import SkillMeta, get_skill, load_skill_index, match_escalation_skill

__all__ = [
    "HarnessBudget",
    "PlanNode",
    "RetrievalPlan",
    "SkillMeta",
    "classify_complexity",
    "get_skill",
    "heuristic_complexity",
    "load_skill_index",
    "match_escalation_skill",
    "run_harness",
    "try_harness_before_retrieve",
]
