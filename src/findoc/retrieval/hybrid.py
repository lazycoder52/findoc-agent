"""Unified HybridRetriever coordinating Dense, BM25, RRF, and Cross-Encoder Reranker."""

from __future__ import annotations

import time

from findoc.config import Settings, get_settings
from findoc.retrieval.bm25 import BM25Retriever
from findoc.retrieval.dense import DenseRetriever
from findoc.retrieval.models import ChunkType, RetrievalFilter, RetrievalMode, RetrievalResult
from findoc.retrieval.reranker import CrossEncoderReranker, get_reranker
from findoc.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Orchestrates dense, BM25, RRF fusion, and optional cross-encoder reranking."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        dense: DenseRetriever | None = None,
        bm25: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.dense = dense or DenseRetriever(self.settings)
        self.bm25 = bm25 or BM25Retriever(self.settings)
        self._reranker = reranker

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = get_reranker(self.settings)
        return self._reranker

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int = 5,
        candidate_k: int | None = None,
        company: str | None = None,
        fiscal_year: str | None = None,
        doc_id: str | None = None,
        chunk_type: ChunkType | None = None,
    ) -> RetrievalResult:
        """Execute retrieval in the requested mode and return ranked chunks with latency."""
        cand_k = max(top_k, candidate_k or self.settings.retrieval_candidate_k)
        flt = RetrievalFilter(
            company=company,
            fiscal_year=fiscal_year,
            doc_id=doc_id,
            chunk_type=chunk_type,
        )

        start = time.perf_counter()
        if mode == "dense":
            results = self.dense.search(query, top_k=top_k, filters=flt)
        elif mode == "bm25":
            results = self.bm25.search(query, top_k=top_k, filters=flt)
        elif mode == "hybrid_rrf":
            dense_hits = self.dense.search(query, top_k=cand_k, filters=flt)
            bm25_hits = self.bm25.search(query, top_k=cand_k, filters=flt)
            results = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self.settings.rrf_k,
                top_k=top_k,
            )
        elif mode == "hybrid_rrf_rerank":
            dense_hits = self.dense.search(query, top_k=cand_k, filters=flt)
            bm25_hits = self.bm25.search(query, top_k=cand_k, filters=flt)
            fused = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self.settings.rrf_k,
                top_k=cand_k,
            )
            results = self.reranker.rerank(query, fused, top_k=top_k)
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            query=query,
            mode=mode,
            filters=flt,
            results=results,
            latency_ms=round(elapsed_ms, 2),
        )
