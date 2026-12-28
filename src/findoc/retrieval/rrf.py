"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked retrieval lists."""

from __future__ import annotations

from collections.abc import Sequence

from findoc.retrieval.models import RetrievalChunk


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievalChunk]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[RetrievalChunk]:
    """Fuse ranked chunk lists via RRF: `score(d) = sum(1 / (k + rank_i(d)))`."""
    if k <= 0:
        raise ValueError(f"RRF constant k must be positive, got {k}")
    if top_k <= 0:
        return []

    scores: dict[int, float] = {}
    best_chunk: dict[int, RetrievalChunk] = {}
    sources: dict[int, dict[str, dict[str, float | int]]] = {}

    for chunk_list in ranked_lists:
        for position, chunk in enumerate(chunk_list, start=1):
            cid = chunk.chunk_id
            rrf_contrib = 1.0 / (k + position)
            scores[cid] = scores.get(cid, 0.0) + rrf_contrib
            if cid not in best_chunk:
                best_chunk[cid] = chunk
                sources[cid] = {}
            sources[cid][chunk.retriever] = {
                "rank": position,
                "score": round(chunk.score, 6),
                "rrf_contrib": round(rrf_contrib, 6),
            }

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    fused: list[RetrievalChunk] = []
    for rank, (cid, total_score) in enumerate(ordered, start=1):
        base = best_chunk[cid]
        meta = dict(base.metadata)
        meta["rrf_sources"] = sources[cid]
        meta["rrf_score"] = round(total_score, 6)
        fused.append(
            base.model_copy(
                update={
                    "score": float(total_score),
                    "rank": rank,
                    "retriever": "hybrid_rrf",
                    "metadata": meta,
                }
            )
        )
    return fused
