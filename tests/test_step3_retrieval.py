"""Step 3 tests: BM25 tokenizer, RRF math, live retrievers, and dev-30 ground truth."""

from __future__ import annotations

from pathlib import Path

from findoc.evals.retrieval_ablation import (
    compute_query_metrics,
    deduplicate_ranked_pages,
    load_eval_dataset,
    validate_ground_truth_pages,
)
from findoc.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalChunk,
    RetrievalFilter,
    reciprocal_rank_fusion,
    tokenize_financial,
)


def _make_chunk(
    chunk_id: int,
    doc_id: str,
    page_num: int,
    score: float,
    retriever: str,
) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        company="TestCorp",
        fiscal_year="FY25",
        page_num=page_num,
        chunk_index=0,
        section="Test",
        chunk_type="text",
        content=f"content {chunk_id}",
        score=score,
        rank=1,
        retriever=retriever,
    )


def test_tokenize_financial_preserves_domain_terms() -> None:
    tokens = tokenize_financial("Q4 FY25 GNPA 1.33% O2C EBITDA 1,62,990 crore CET-1")
    assert "q4" in tokens
    assert "fy25" in tokens
    assert "gnpa" in tokens
    assert "1.33" in tokens
    assert "o2c" in tokens
    assert "ebitda" in tokens
    assert "162990" in tokens
    assert "crore" in tokens
    assert "cet" in tokens
    assert "the" not in tokenize_financial("the and of revenue")


def test_reciprocal_rank_fusion_math_and_dedup() -> None:
    dense = [
        _make_chunk(10, "d1", 1, 0.9, "dense"),
        _make_chunk(20, "d1", 2, 0.8, "dense"),
    ]
    bm25 = [
        _make_chunk(20, "d1", 2, 12.0, "bm25"),
        _make_chunk(30, "d2", 5, 9.0, "bm25"),
    ]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=5)
    assert [c.chunk_id for c in fused] == [20, 10, 30]
    expected_20 = (1.0 / 62) + (1.0 / 61)
    assert abs(fused[0].score - expected_20) < 1e-9
    assert set(fused[0].metadata["rrf_sources"].keys()) == {"dense", "bm25"}


def test_dedup_pages_and_query_metrics() -> None:
    chunks = [
        _make_chunk(1, "doc_a", 7, 0.9, "dense"),
        _make_chunk(2, "doc_a", 7, 0.8, "dense"),
        _make_chunk(3, "doc_b", 3, 0.7, "dense"),
    ]
    pages = deduplicate_ranked_pages(chunks, top_k=5)
    assert pages == [("doc_a", 7), ("doc_b", 3)]
    metrics = compute_query_metrics(pages, {("doc_b", 3), ("doc_c", 9)})
    assert abs(metrics["recall"] - 0.5) < 1e-9
    assert abs(metrics["mrr"] - 0.5) < 1e-9
    assert metrics["hit"] == 1.0


def test_dense_retriever_and_metadata_filter() -> None:
    dense = DenseRetriever()
    hits = dense.search(
        "Net interest income and profit before tax FY25",
        top_k=5,
        filters=RetrievalFilter(company="ICICI Bank", fiscal_year="FY25"),
    )
    assert len(hits) == 5
    assert all(h.company == "ICICI Bank" for h in hits)
    assert all(h.fiscal_year == "FY25" for h in hits)
    assert all(h.retriever == "dense" for h in hits)


def test_bm25_retriever_and_metadata_filter() -> None:
    bm25 = BM25Retriever()
    count = bm25.refresh()
    assert count >= 1000
    hits = bm25.search(
        "1,62,990 revenue from operations",
        top_k=5,
        filters=RetrievalFilter(company="Infosys"),
    )
    assert len(hits) == 5
    assert all(h.company == "Infosys" for h in hits)
    assert hits[0].score > 0.0
    assert any("1,62,990" in h.content for h in hits)


def test_hybrid_rrf_and_reranker_pipeline() -> None:
    hybrid = HybridRetriever()
    rrf_res = hybrid.search(
        "ICICI Bank profit and loss statement net interest income FY2025",
        mode="hybrid_rrf",
        top_k=5,
        candidate_k=15,
    )
    assert len(rrf_res.results) == 5
    assert rrf_res.mode == "hybrid_rrf"

    rerank_res = hybrid.search(
        "ICICI Bank profit and loss statement net interest income FY2025",
        mode="hybrid_rrf_rerank",
        top_k=5,
        candidate_k=10,
    )
    assert len(rerank_res.results) == 5
    assert rerank_res.mode == "hybrid_rrf_rerank"
    assert any(
        c.doc_id == "icici_fy25_investor_pres" and c.page_num == 7
        for c in rerank_res.results
    )


def test_dev_30_ground_truth_pages_exist_in_db() -> None:
    items = load_eval_dataset(Path("data/evals/retrieval_dev_30.jsonl"))
    assert len(items) == 30
    missing = validate_ground_truth_pages(items)
    assert missing == [], f"Missing ground truth pages: {missing}"
