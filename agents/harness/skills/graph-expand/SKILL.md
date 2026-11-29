---
name: graph-expand
description: After a fused Evidence Engine pass, take one extra Knowledge Graph hop when the query is relational.
tools: [retrieve_evidence, expand_graph]
max_rounds: 2
triggers: [related to, relationship, connected to]
---

# graph-expand

An extra graph hop on top of the fused hit list — not a replacement for the
Evidence Engine, and not the deleted `GraphSearch` ReAct tool.

## When to use

- The query asks how entities relate, connect, or affect each other.
- The fused list names entities that a one-hop traversal could expand.

## Procedure

1. Call `retrieve_evidence(query)` once (full Evidence Engine).
2. Call `expand_graph(entity_or_query)` once — one extra Neo4j hop, User-scoped
   at both path endpoints.
3. Merge graph hits into Evidence by `dedup_key`. Stop.
4. Synthesize with the tool-less synthesizer.

## Stop conditions

- Both steps have run, or the second step is skipped because the budget
  has no remaining round.
- Do not walk the graph unbounded. `expand_graph` already clamps hops.

## Invariants

- `user_id` is required on the tool instance. Both Cypher endpoints stay scoped.
- The synthesizer still has `tools=[]`.
