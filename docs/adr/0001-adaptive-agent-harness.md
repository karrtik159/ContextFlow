---
status: accepted
---

# Adaptive Agent Harness over ReAct retrieval

A Knowledge Query already gathers Evidence through a deterministic Evidence Engine. The former ReAct gatherer was removed because it was slow, untraced, and unsafe: it asked a model to invent fusion from prose, and pairing the writer of a Grounded Answer with retrieval tools reopens stored-injection into another User's Corpus. We will add an Adaptive Agent Harness that runs only when the query is multi-hop, Evidence is insufficient, or a Skill matches — not restore ReAct, and not put CrewAI Flows or LangGraph on this path.

## Considered Options

**Restore ReAct retrieval.** A gatherer that calls per-arm search tools in a thought/action/observation loop. Rejected: the plan fragments inside a transcript instead of becoming a Retrieval Plan; each tool costs a sequential model turn; fusion is unfalsifiable; and giving the Answer writer those tools violates the boundary that Evidence is untrusted. Restoring that loop would undo the Evidence Engine.

**CrewAI Flows on the Knowledge Query path.** Rejected: Flows are a role-play graph for multi-agent teams. A Knowledge Query needs a budgeted single-controller loop that loads Skills and records a Retrieval Plan. CrewAI remains the right shape for MemoryCrew (entity extraction, then graph update) and, until measured otherwise, for SupportCrew as the tool-less writer of the Answer. Putting Flows on gathering would recouple orchestration to a framework that already conflicts with the voice worker's telemetry stack.

**LangGraph on the Knowledge Query path.** Rejected: this context already has an Evidence Engine and a Retrieval Trace as the orchestration spine. LangGraph would duplicate that graph for auditability we already persist, and it would invite a second source of truth for stage order, budgets, and User scope.

**Custom asyncio Agent Harness.** Chosen. The default Knowledge Query stays one Evidence Engine pass, then a tool-less writer of the Answer. When a Planner emits a Retrieval Plan, the Agent Harness executes it by loading Skills and invoking the Evidence Engine as a tool — not by replacing the engine with per-arm search. The loop is bounded; exceeding budget synthesizes from whatever Evidence exists, or Abstention, never an unbounded ReAct transcript.

## Consequences

- The Agent Harness is adaptive, not default-on. Simple factual lookups stay on the Evidence Engine. A future reader should not "fix" latency by restoring ReAct or by adopting Flows or LangGraph on this path.
- The Planner emits a Retrieval Plan. It does not write the Answer and does not consume raw Evidence. Skills are product procedures for the harness, not CrewAI Agents and not developer skills.
- The Retrieval Trace remains the account of gathering. When the harness runs, the Conversation Conclusion's Answer Route must say so rather than silently reuse another route.
- **Invariants.** The writer of a Grounded Answer stays tool-less and receives fenced Evidence only. The Evidence Engine is invoked as a tool; it is not replaced. MemoryCrew stays CrewAI. SupportCrew stays the Answer writer until a measured `SYNTHESIS_BACKEND=direct` flip; that flip is a measurement gate, not this decision.
