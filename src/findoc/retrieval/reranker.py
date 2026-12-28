"""Local cross-encoder reranker (default: BAAI/bge-reranker-base)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import CrossEncoder

from findoc.config import Settings, get_settings
from findoc.retrieval.models import RetrievalChunk


class CrossEncoderReranker:
    """Reranks candidate chunks by scoring (query, chunk_text) pairs jointly."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        max_length: int = 512,
        max_chars: int = 2000,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.max_chars = max_chars
        self._model = CrossEncoder(model_name, max_length=max_length)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalChunk],
        *,
        top_k: int = 5,
        batch_size: int = 16,
    ) -> list[RetrievalChunk]:
        """Score candidate chunks against `query` and return top_k sorted descending."""
        if not candidates or top_k <= 0:
            return []

        pairs = [(query, c.content[: self.max_chars]) for c in candidates]
        raw_scores = self._model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

        scored = [
            (float(score), c.chunk_id, c)
            for score, c in zip(raw_scores, candidates, strict=True)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))

        reranked: list[RetrievalChunk] = []
        for rank, (score, _, chunk) in enumerate(scored[:top_k], start=1):
            meta = dict(chunk.metadata)
            meta.setdefault("rrf_score", round(chunk.score, 6))
            meta["rerank_score"] = round(score, 6)
            meta["reranker_model"] = self.model_name
            reranked.append(
                chunk.model_copy(
                    update={
                        "score": score,
                        "rank": rank,
                        "retriever": "hybrid_rrf_rerank",
                        "metadata": meta,
                    }
                )
            )
        return reranked


@lru_cache(maxsize=2)
def _cached_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name)


def get_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    """Return a cached CrossEncoderReranker configured by Settings."""
    cfg = settings or get_settings()
    return _cached_reranker(cfg.reranker_model)
