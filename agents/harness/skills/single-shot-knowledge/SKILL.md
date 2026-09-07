---
name: single-shot-knowledge
description: Today's default Knowledge Query path — one Evidence Engine pass, then a tool-less synthesizer. Use implicitly for factual lookups and single-entity questions.
tools: [retrieve_evidence]
max_rounds: 1
triggers: []
---

# single-shot-knowledge

This Skill documents the default Knowledge Query path. The complexity gate
selects it implicitly; the harness does not need to run for ordinary lookups.

## When to use

- Factual lookup, single entity, "what is X in my docs".
- The query is not multi-hop, comparative, or relational.

## Procedure

1. Call `retrieve_evidence(query)` once. That is the whole Evidence Engine
   (dense + sparse + graph + memory + RRF + rerank), not a per-arm tool choice.
2. Stop. Hand the fused Evidence to `synthesize()`. Do not iterate.
3. If Evidence is empty, the caller may escalate to `retry-on-insufficient`.

## Stop conditions

- One retrieve has completed, whether or not it returned Chunks.
- Do not call a planner. Do not expand the graph. Do not rewrite.

## Invariants

- `user_id` is bound on the tool, never passed as an argument.
- The synthesizer holds no tools and never sees this Skill's procedure.
