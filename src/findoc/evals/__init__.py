"""Retrieval ablation, golden benchmark evaluation, and offline JSONL replay."""

from findoc.evals.retrieval_ablation import (
    compute_query_metrics,
    deduplicate_ranked_pages,
    load_eval_dataset,
    run_ablation,
    validate_ground_truth_pages,
)

__all__ = [
    "compute_query_metrics",
    "deduplicate_ranked_pages",
    "load_eval_dataset",
    "run_ablation",
    "validate_ground_truth_pages",
]
