"""Retrieval ablation, golden benchmark evaluation, and offline JSONL replay."""

from findoc.evals.golden_eval import (
    check_expected_numbers,
    evaluate_golden,
    load_golden_dataset,
    run_calculator_security_probe,
    validate_golden_pages,
    wilson_ci,
)
from findoc.evals.retrieval_ablation import (
    compute_query_metrics,
    deduplicate_ranked_pages,
    load_eval_dataset,
    run_ablation,
    validate_ground_truth_pages,
)

__all__ = [
    "check_expected_numbers",
    "compute_query_metrics",
    "deduplicate_ranked_pages",
    "evaluate_golden",
    "load_eval_dataset",
    "load_golden_dataset",
    "run_ablation",
    "run_calculator_security_probe",
    "validate_golden_pages",
    "validate_ground_truth_pages",
    "wilson_ci",
]
