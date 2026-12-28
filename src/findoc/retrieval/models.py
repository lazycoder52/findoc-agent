"""Pydantic v2 models for hybrid retrieval requests, chunks, and results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"]
ChunkType = Literal["text", "table"]


class RetrievalFilter(BaseModel):
    """Metadata filters applied uniformly across dense and BM25 retrievers."""

    company: str | None = None
    fiscal_year: str | None = None
    doc_id: str | None = None
    chunk_type: ChunkType | None = None


class RetrievalChunk(BaseModel):
    """A ranked chunk returned by a retriever, fusion step, or reranker."""

    chunk_id: int
    doc_id: str
    company: str
    fiscal_year: str
    page_num: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    section: str = ""
    chunk_type: ChunkType
    content: str
    score: float
    rank: int = Field(gt=0)
    retriever: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Container for a single retrieval invocation and its latency."""

    query: str
    mode: RetrievalMode
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    results: list[RetrievalChunk] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
