"""4-way retrieval ablation runner: Dense vs BM25 vs Hybrid RRF vs Hybrid RRF + Reranker."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from findoc.config import Settings, get_settings
from findoc.db import get_connection
from findoc.retrieval.hybrid import HybridRetriever
from findoc.retrieval.models import RetrievalChunk, RetrievalMode

DEFAULT_DEV_DATASET = Path("data/evals/retrieval_dev_30.jsonl")
DEFAULT_RUNS_DIR = Path("data/evals/runs")
ABLATION_MODES: tuple[RetrievalMode, ...] = (
    "dense",
    "bm25",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
)


class RelevantPage(BaseModel):
    doc_id: str
    page_num: int = Field(gt=0)


class RetrievalEvalItem(BaseModel):
    query_id: str
    query: str
    company: str | None = None
    fiscal_year: str | None = None
    category: str = "general"
    relevant_pages: list[RelevantPage] = Field(min_length=1)
    notes: str = ""


def load_eval_dataset(path: Path) -> list[RetrievalEvalItem]:
    """Load and validate a JSONL retrieval evaluation benchmark."""
    items: list[RetrievalEvalItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(RetrievalEvalItem.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL item at {path}:{line_no}: {exc}") from exc
    if not items:
        raise ValueError(f"Dataset {path} is empty.")
    return items


def validate_ground_truth_pages(
    items: list[RetrievalEvalItem],
    settings: Settings | None = None,
) -> list[str]:
    """Verify every ground-truth `(doc_id, page_num)` exists in PostgreSQL `chunks`."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT doc_id, page_num FROM chunks")
            existing = {(r[0], int(r[1])) for r in cur.fetchall()}

    missing: list[str] = []
    for item in items:
        for rp in item.relevant_pages:
            if (rp.doc_id, rp.page_num) not in existing:
                missing.append(f"{item.query_id}: ({rp.doc_id}, p.{rp.page_num})")
    return missing


def deduplicate_ranked_pages(
    chunks: list[RetrievalChunk],
    *,
    top_k: int = 5,
) -> list[tuple[str, int]]:
    """Collapse ranked chunks into ordered unique `(doc_id, page_num)` pairs up to `top_k`."""
    seen: set[tuple[str, int]] = set()
    pages: list[tuple[str, int]] = []
    for chunk in chunks:
        key = (chunk.doc_id, chunk.page_num)
        if key in seen:
            continue
        seen.add(key)
        pages.append(key)
        if len(pages) >= top_k:
            break
    return pages


def compute_query_metrics(
    ranked_pages: list[tuple[str, int]],
    relevant_pages: set[tuple[str, int]],
) -> dict[str, float]:
    """Compute Recall@K, MRR@K, and Hit@K for a single query's unique ranked pages."""
    if not relevant_pages:
        return {"recall": 0.0, "mrr": 0.0, "hit": 0.0}

    hits = [p for p in ranked_pages if p in relevant_pages]
    recall = len(hits) / len(relevant_pages)
    hit = 1.0 if hits else 0.0

    mrr = 0.0
    for rank, page in enumerate(ranked_pages, start=1):
        if page in relevant_pages:
            mrr = 1.0 / rank
            break

    return {"recall": recall, "mrr": mrr, "hit": hit}


def _corpus_counts(settings: Settings) -> dict[str, int]:
    with get_connection(settings, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents")
            docs = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM chunks")
            chunks = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM page_tables")
            tables = int(cur.fetchone()[0])
    return {"documents": docs, "chunks": chunks, "page_tables": tables}


def run_ablation(
    dataset_path: Path = DEFAULT_DEV_DATASET,
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    modes: tuple[RetrievalMode, ...] = ABLATION_MODES,
    settings: Settings | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run live multi-mode retrieval ablation and persist the full run log JSON."""
    cfg = settings or get_settings()
    items = load_eval_dataset(dataset_path)
    missing = validate_ground_truth_pages(items, cfg)
    if missing:
        raise ValueError(f"Ground-truth pages missing from DB: {missing}")

    retriever = HybridRetriever(cfg)
    # Warm up dense embedder and BM25 index before timing ablation queries
    retriever.bm25.refresh()
    _ = retriever.dense.embedder.embed_query("warmup")
    if "hybrid_rrf_rerank" in modes:
        _ = retriever.reranker

    mode_summaries: dict[str, dict[str, Any]] = {}
    per_mode_details: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        print(f"Running mode={mode} on {len(items)} queries...", file=sys.stderr, flush=True)
        recalls: list[float] = []
        mrrs: list[float] = []
        hits: list[float] = []
        latencies: list[float] = []
        details: list[dict[str, Any]] = []

        for item in items:
            # Fetch extra chunks before page dedup so top_k unique pages can be filled cleanly
            fetch_k = max(top_k * 3, candidate_k) if mode != "hybrid_rrf_rerank" else top_k * 3
            if mode == "hybrid_rrf_rerank":
                fetch_k = min(fetch_k, candidate_k)

            res = retriever.search(
                item.query,
                mode=mode,
                top_k=fetch_k,
                candidate_k=candidate_k,
                company=item.company,
                fiscal_year=item.fiscal_year,
            )
            ranked_pages = deduplicate_ranked_pages(res.results, top_k=top_k)
            rel_set = {(rp.doc_id, rp.page_num) for rp in item.relevant_pages}
            qm = compute_query_metrics(ranked_pages, rel_set)

            recalls.append(qm["recall"])
            mrrs.append(qm["mrr"])
            hits.append(qm["hit"])
            latencies.append(res.latency_ms)

            details.append(
                {
                    "query_id": item.query_id,
                    "query": item.query,
                    "company": item.company,
                    "category": item.category,
                    "relevant_pages": [
                        {"doc_id": rp.doc_id, "page_num": rp.page_num}
                        for rp in item.relevant_pages
                    ],
                    "retrieved_pages": [
                        {"doc_id": d, "page_num": p} for d, p in ranked_pages
                    ],
                    "recall_at_k": round(qm["recall"], 4),
                    "mrr_at_k": round(qm["mrr"], 4),
                    "hit_at_k": round(qm["hit"], 4),
                    "latency_ms": round(res.latency_ms, 2),
                }
            )

        mode_summaries[mode] = {
            f"recall@{top_k}": round(statistics.mean(recalls), 4),
            f"mrr@{top_k}": round(statistics.mean(mrrs), 4),
            f"hit@{top_k}": round(statistics.mean(hits), 4),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "p50_latency_ms": round(statistics.median(latencies), 2),
            "p95_latency_ms": round(
                sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2
            ),
            "queries": len(items),
        }
        per_mode_details[mode] = details

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"step3_retrieval_ablation_{timestamp}.json"

    payload: dict[str, Any] = {
        "run_timestamp_utc": timestamp,
        "dataset": str(dataset_path).replace("\\", "/"),
        "query_count": len(items),
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rrf_k": cfg.rrf_k,
        "embedding_model": cfg.embedding_model,
        "reranker_model": cfg.reranker_model,
        "corpus": _corpus_counts(cfg),
        "summary": mode_summaries,
        "per_query": per_mode_details,
    }
    run_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload, run_path


def format_markdown_table(payload: dict[str, Any]) -> str:
    k = payload["top_k"]
    lines = [
        f"| Mode | Recall@{k} | MRR@{k} | Hit@{k} | Mean Latency (ms) | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "dense": "Dense-Only (`pgvector`)",
        "bm25": "BM25-Only (`rank-bm25`)",
        "hybrid_rrf": "Hybrid RRF",
        "hybrid_rrf_rerank": "Hybrid RRF + Reranker",
    }
    for mode, stats in payload["summary"].items():
        lines.append(
            f"| {labels.get(mode, mode)} "
            f"| {stats[f'recall@{k}']:.4f} "
            f"| {stats[f'mrr@{k}']:.4f} "
            f"| {stats[f'hit@{k}']:.4f} "
            f"| {stats['mean_latency_ms']:.2f} "
            f"| {stats['p50_latency_ms']:.2f} "
            f"| {stats['p95_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-way retrieval ablation benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DEV_DATASET)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    args = parser.parse_args()

    payload, run_path = run_ablation(
        dataset_path=args.dataset,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        runs_dir=args.runs_dir,
    )
    print(f"Run log saved to: {run_path}")
    print(format_markdown_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
