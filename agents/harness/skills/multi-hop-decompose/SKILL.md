---
name: multi-hop-decompose
description: Split a multi-hop or compare question into a Retrieval Plan DAG and retrieve independent nodes in parallel.
tools: [decompose_query, retrieve_evidence]
max_rounds: 3
triggers: [compare, versus, difference between, then, followed by, after that]
---

# multi-hop-decompose

The Planner emits an external DAG. It does not write the Answer and must not
be given raw Evidence when summaries suffice.

## When to use

- The question chains hops ("A then B").
- The question compares two Documents or policies.
- Complexity gate returned `needs_plan` and no more specific Skill matched.

## Procedure

1. Planner emits a Pydantic `RetrievalPlan` (at most 4 nodes). Independent
   nodes have empty `depends_on`.
2. Execute a ready wave in parallel: each node calls `retrieve_evidence`
   (or `expand_graph` if the node says so).
3. Dependent nodes see parent *summaries* — citation labels, sources, scores,
   counts — not raw Chunk text and not a ReAct transcript.
4. Merge and re-label Evidence. Stop when the DAG is done or the budget
   (`max_rounds`, reserved synthesis slot) is exhausted.
5. Hand fused Evidence to the tool-less `synthesize()`.

## Stop conditions

- Every node has run, or a wave cannot start because of budget.
- Never let the Planner draft the user-facing Answer.

## Invariants

- Tenant scope is structural on every tool. Not a kickoff input.
- Do not restore per-arm Vector/Graph/MemorySearch tools.
