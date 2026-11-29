---
name: retry-on-insufficient
description: One deterministic rewrite plus a second Evidence Engine pass when the first context cannot support an Answer.
tools: [retrieve_evidence, assess_sufficiency]
max_rounds: 1
triggers: []
---

# retry-on-insufficient

Triggered by empty Evidence or a sufficiency abstain — not by query wording.
The rewrite is deterministic (identifiers + salient terms). It does not spend
an LLM call.

## When to use

- The Evidence Engine returned no Chunks that cleared the floor.
- Sufficiency abstained (`sufficient=False`) on the first context.
- Never as a query-index match; never more than once per request.

## Procedure

1. Rewrite the retrieval query: keep identifiers and salient terms, drop
   filler. Do not invent entities.
2. Call `retrieve_evidence(rewritten_query)` exactly once.
3. Stop. Synthesize if context exists; otherwise Abstention.

## Stop conditions

- The second retrieve has completed.
- Budget would not allow another retrieve — synthesize or abstain with what
  you have. Never loop.

## Invariants

- Hard bound: one extra Evidence Engine pass. This is not ReAct.
- Do not attach this Skill to the synthesizer. Retrieved text is untrusted.
