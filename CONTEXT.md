# ContextFlow

ContextFlow supports tenant-scoped conversational applications that answer from a user's Corpus, conversation history, Knowledge Graph, and Long-Term Memory. This glossary defines the domain concepts and the boundaries between fast conversation, evidence-backed answers, and persistent context.

## Actors and conversation

**User**:
A person who owns a private conversational context. A User is the tenant boundary for Chat Sessions, Documents, Messages, Memories, Corpus content, and answer history.
_Avoid_: account, customer, client

**Anonymous caller**:
A caller without an established User scope. An Anonymous caller may not request tenant-scoped knowledge or memory.
_Avoid_: anonymous user, default user

**Deactivated User**:
A User who may no longer log in or use tokens. Their data is kept. Internal service callers are not stopped by deactivation.
_Avoid_: disabled account, banned user

**Chat Session**:
A User-owned conversation that groups Messages and gives them a shared conversational history.
_Avoid_: thread, conversation ID

**Message**:
One user, assistant, or system turn recorded within a Chat Session. A Message may become searchable conversation context, but it is not itself a Long-Term Memory.
_Avoid_: chat record, utterance

**Conversation Conclusion**:
The meaningful result of one User query: its Answer, route, outcome, grounding status, evidence reference, and operational facts.
_Avoid_: response object, request result

## Knowledge and context

**Document**:
A User-owned source of knowledge, such as an uploaded file, pasted text, or fetched resource, that can become part of the Corpus.
_Avoid_: file, source file, artifact

**Chunk**:
A retrievable span of one Document that preserves enough source context to support an Answer.
_Avoid_: fragment, passage record

**Corpus**:
The User-owned collection of Documents and their retrievable Chunks that forms the primary knowledge base for a Knowledge Query.
_Avoid_: dataset, document store

**Corpus Epoch**:
The monotonic revision of a User's Corpus. A derived Answer associated with an older epoch is stale for that User, even if the old data remains available.
_Avoid_: corpus version, cache generation

**Knowledge Graph**:
A set of User-scoped entities and relationships that supplies structural and multi-hop evidence for a Knowledge Query.
_Avoid_: graph database, relationship store

**Long-Term Memory**:
A persistent User-specific fact, preference, or continuity signal extracted from prior interaction. Long-Term Memory is distinct from the verbatim Message history and from the Document Corpus.
_Avoid_: memory record, chat memory

**Evidence**:
User-scoped material supplied to support an Answer. Evidence can come from the Corpus, Messages, Knowledge Graph, or Long-Term Memory, and its origin must remain distinguishable when it affects trust.
_Avoid_: context blob, retrieved text

## Query outcomes

**Knowledge Query**:
A User question whose trustworthy answer depends on Evidence from the User's context.
_Avoid_: RAG request, retrieval request

**Direct Chat**:
A query answered without consulting User-scoped Evidence because it does not require the knowledge context.
_Avoid_: simple request, non-RAG request

**Context Prefetch**:
An attempt to supply likely conversational Evidence before a response is generated. Context Prefetch is suggestive context, not a Grounded Answer and not proof that a Knowledge Query has been resolved.
_Avoid_: warmup search, preload

**Grounded Answer**:
An Answer whose supported claims are traceable to the Evidence supplied for that query. Grounded status is earned by evidence and citation validation, not by successful model generation alone.
_Avoid_: accurate answer, retrieved answer

**Degraded Answer**:
An Answer produced after the preferred Knowledge Query path could not complete or could not produce a plausible result. A Degraded Answer remains useful conversation output but is not treated as grounded knowledge.
_Avoid_: fallback response, partial answer

**Abstention**:
An explicit conclusion that the available Evidence does not support an Answer. Abstention is an honest outcome, not a retrieval failure.
_Avoid_: empty result, no-answer error

**Answer Route**:
The declared path by which a Conversation Conclusion was produced: a Cached Answer, Direct Chat, Grounded Knowledge answer, or Degraded Answer. The route is an observability fact and must not be silently rewritten after the conclusion.
_Avoid_: handler branch, model path

**Retrieval Trace**:
The recorded account of how a Knowledge Query gathered and evaluated Evidence, including stage outcomes, timing, and the final selected Chunks.
_Avoid_: debug log, request log

## Planned evidence gathering

**Evidence Engine**:
The deterministic, User-scoped producer of ranked Evidence for a Knowledge Query. It is not an agent.
_Avoid_: retrieval agent, search agent, context gatherer

**Agent Harness**:
The bounded controller for planned evidence gathering on a Knowledge Query that exceeds a single Evidence Engine pass.
_Avoid_: retrieval crew, react loop, agent framework

**Skill**:
A named product procedure the Agent Harness may load, stating when to apply it, how to gather Evidence, and when to stop.
_Avoid_: agent, CrewAI Agent, developer skill

**Retrieval Plan**:
An explicit directed graph of evidence-gathering steps, kept outside any model transcript.
_Avoid_: thought chain, action history, react transcript

**Planner**:
The planning role that emits a Retrieval Plan. It does not write the Answer and does not consume raw Evidence.
_Avoid_: synthesizer, answer writer, retrieval agent

## Derived knowledge and measurement

**Semantic Answer Cache**:
A User-scoped store of previously produced Answers that may be reused only while their Corpus Epoch, generation identity, freshness, and grounding requirements remain valid.
_Avoid_: response cache, generic cache

**Model Usage Event**:
One measured model operation associated with a Conversation Conclusion, including its operation, model identity, token usage, request count, and pricing state.
_Avoid_: token log, billing row

**Grounding status**:
The trust classification of an Answer: Grounded Answer, Degraded Answer, Direct Chat output, or Abstention. Grounding status controls whether an Answer can become Semantic Answer Cache content.
_Avoid_: confidence score, answer quality

## Relationships and boundaries

- A User owns Chat Sessions, Documents, Messages, Long-Term Memories, and Corpus content.
- A Chat Session contains Messages; a Message is conversational history, not automatically a Long-Term Memory.
- Documents form the Corpus; Chunks are retrievable spans of Documents.
- A Knowledge Query may use Evidence from several sources, but Evidence remains User-scoped and source-distinguishable.
- A Knowledge Query uses the Evidence Engine to produce ranked Evidence; the Evidence Engine is not an agent.
- An Agent Harness runs only when a Knowledge Query needs planned gathering beyond one Evidence Engine pass.
- A Planner emits a Retrieval Plan; the Agent Harness executes that plan by loading Skills.
- A Skill directs planned gathering; it does not write the Answer.
- The writer of a Grounded Answer receives Evidence and does not gather it.
- Context Prefetch may prepare Evidence for a voice turn, but only a validated Grounded Answer can claim support for its answer.
- A Corpus mutation advances the Corpus Epoch and invalidates derived Answers from earlier epochs.
- A Conversation Conclusion records the Answer Route and Grounding status, while a Retrieval Trace explains how Evidence was selected.
- An Anonymous caller has no User scope and therefore cannot access tenant-scoped Evidence, Memories, or Semantic Answer Cache entries.
