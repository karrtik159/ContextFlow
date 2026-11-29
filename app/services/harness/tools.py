"""
Tenant-bound harness tools.

These are Pydantic-bound callables the Agent Harness may invoke. They are
deliberately NOT CrewAI ``BaseTool`` subclasses: the synthesizer must stay
tool-less, and a CrewAI tool is one decorator away from being attached to
an agent that reads untrusted Evidence.

``user_id`` is a required constructor field, never part of the LLM-facing
``args_schema``. ``retrieve_evidence`` wraps the whole Evidence Engine
(``run_retrieval``) — not the deleted per-arm Vector/Graph/MemorySearch tools.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.services.retrieval.contracts import RetrievalTrace, RetrievedChunk

logger = logging.getLogger(__name__)

RetrieveFn = Callable[..., Awaitable[RetrievalTrace]]


def _require_user_id(user_id: str, fn: str) -> str:
    if not user_id:
        raise ValueError(f"{fn} requires a user_id — tools are tenant-scoped.")
    return user_id


def evidence_summary(chunks: list[RetrievedChunk]) -> str:
    """Counts, labels, and scores — not raw Chunk text."""
    if not chunks:
        return "0 chunks"
    parts = [
        f"{c.citation_label or '?'} source={c.source} score={c.score:.3f} chars={len(c.text)}" for c in chunks[:12]
    ]
    return f"{len(chunks)} chunks: " + "; ".join(parts)


# ── retrieve_evidence ───────────────────────────────────────


class RetrieveEvidenceInput(BaseModel):
    """LLM-facing schema. Deliberately carries no user_id."""

    query: str = Field(description="Search query to run through the Evidence Engine.")


class RetrieveEvidenceTool(BaseModel):
    """Whole Evidence Engine: dense + sparse + graph + memory + RRF + rerank."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: ClassVar[type[BaseModel]] = RetrieveEvidenceInput
    user_id: str
    db: AsyncSession | None = None
    original_query: str = ""
    query_embedding: list[float] = Field(default_factory=list)
    retrieve_fn: Any = None

    async def run(self, query: str) -> RetrievalTrace:
        _require_user_id(self.user_id, "retrieve_evidence")
        retrieve = self.retrieve_fn
        if retrieve is None:
            from app.services.retrieval.pipeline import run_retrieval

            retrieve = run_retrieval
        embedding = await _embedding_for(query, self.original_query, self.query_embedding)
        return await retrieve(
            self.db,
            user_id=self.user_id,
            original_query=self.original_query or query,
            retrieval_query=query,
            query_embedding=embedding,
        )


# ── expand_graph ────────────────────────────────────────────


class ExpandGraphInput(BaseModel):
    entity_or_query: str = Field(description="Entity name or relational query for one extra graph hop.")


class ExpandGraphTool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: ClassVar[type[BaseModel]] = ExpandGraphInput
    user_id: str

    async def run(self, entity_or_query: str) -> list[RetrievedChunk]:
        _require_user_id(self.user_id, "expand_graph")
        from app.services.retrieval.sources import search_graph

        return await search_graph(query=entity_or_query, user_id=self.user_id, max_hops=2)


# ── read_document ───────────────────────────────────────────


class ReadDocumentInput(BaseModel):
    document_id: str = Field(description="UUID of a Document owned by the current User.")


class ReadDocumentTool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: ClassVar[type[BaseModel]] = ReadDocumentInput
    user_id: str
    db: AsyncSession | None = None

    async def run(self, document_id: str) -> str:
        _require_user_id(self.user_id, "read_document")
        if self.db is None:
            return ""
        try:
            scoped = uuid.UUID(str(self.user_id))
            doc_id = uuid.UUID(str(document_id))
        except (TypeError, ValueError):
            return ""
        from app.services.corpus.store import get_document

        document = await get_document(self.db, user_id=scoped, document_id=doc_id)
        if document is None:
            return ""
        return document.raw_text or ""


# ── assess_sufficiency ──────────────────────────────────────


class AssessSufficiencyInput(BaseModel):
    query: str = Field(description="The user question to test coverage for.")
    chunk_ids: list[str] = Field(
        default_factory=list,
        description="Citation labels or chunk UUIDs already in hand. Not used to fetch new Evidence.",
    )


class AssessSufficiencyTool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: ClassVar[type[BaseModel]] = AssessSufficiencyInput
    user_id: str
    db: AsyncSession | None = None
    chunks: list[RetrievedChunk] = Field(default_factory=list)

    async def run(self, query: str, chunk_ids: list[str] | None = None):
        _require_user_id(self.user_id, "assess_sufficiency")
        selected = self.chunks
        if chunk_ids:
            wanted = {cid.strip() for cid in chunk_ids}
            selected = [
                c
                for c in self.chunks
                if c.citation_label in wanted or (c.chunk_id is not None and str(c.chunk_id) in wanted)
            ] or self.chunks
        from app.services.retrieval.sufficiency import assess_sufficiency

        try:
            scoped = uuid.UUID(str(self.user_id))
        except (TypeError, ValueError):
            scoped = self.user_id
        return await assess_sufficiency(self.db, query, selected, user_id=scoped)


# ── decompose_query ─────────────────────────────────────────


class DecomposeQueryInput(BaseModel):
    query: str = Field(description="Multi-hop question to split into subqueries.")


class DecomposeQueryTool(BaseModel):
    """Structured subqueries. user_id is bound, never sent to the model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: ClassVar[type[BaseModel]] = DecomposeQueryInput
    user_id: str

    async def run(self, query: str) -> list[str]:
        _require_user_id(self.user_id, "decompose_query")
        from app.services.llm_provider import _get_model_name, get_async_llm_client

        try:
            client = get_async_llm_client()
            model = settings.CLASSIFIER_MODEL or _get_model_name()
            response = await client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=200,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Split the question into independent search subqueries, "
                            "one per line. Keep identifiers intact. No numbering, "
                            "no commentary. At most 4 lines."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
            )
            from app.services.usage import record_response_usage

            record_response_usage(
                operation="harness_decompose",
                provider=settings.LLM_PROVIDER,
                model=model,
                response=response,
            )
            text = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("decompose_query failed, using the original query: %s", exc)
            return [query]

        subqueries: list[str] = []
        seen = {query.casefold()}
        for line in text.splitlines():
            candidate = line.strip().lstrip("-*0123456789. ").strip()
            if len(candidate) < 3 or candidate.casefold() in seen:
                continue
            seen.add(candidate.casefold())
            subqueries.append(candidate)
        return subqueries[:4] or [query]


async def _embedding_for(query: str, original_query: str, fallback: list[float]) -> list[float]:
    if fallback and query.strip() == (original_query or query).strip():
        return fallback
    if not fallback:
        from app.services.embeddings import embed_text_async_safe

        return await embed_text_async_safe(query) or []
    from app.services.embeddings import embed_text_async_safe

    vector = await embed_text_async_safe(query)
    return vector or fallback


# Registered for tenant-scoping tests. Order is stable.
HARNESS_TOOL_PAIRS: list[tuple[type[BaseModel], type[BaseModel]]] = [
    (RetrieveEvidenceInput, RetrieveEvidenceTool),
    (ExpandGraphInput, ExpandGraphTool),
    (ReadDocumentInput, ReadDocumentTool),
    (AssessSufficiencyInput, AssessSufficiencyTool),
    (DecomposeQueryInput, DecomposeQueryTool),
]
