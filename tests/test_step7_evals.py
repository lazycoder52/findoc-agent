"""Step 7 tests: golden-45 integrity, Wilson CI math, and zero-cost prompt-hash replay."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from findoc.evals.golden_eval import (
    DEFAULT_GOLDEN_DATASET,
    DEFAULT_REPLAY_PATH,
    check_expected_numbers,
    check_metric_gates,
    evaluate_golden,
    load_golden_dataset,
    validate_golden_pages,
    wilson_ci,
)
from findoc.evals.retrieval_ablation import load_eval_dataset


def test_golden_45_schema_counts_and_separation_from_dev() -> None:
    golden = load_golden_dataset(DEFAULT_GOLDEN_DATASET)
    dev = load_eval_dataset(Path("data/evals/retrieval_dev_30.jsonl"))

    assert len(golden) == 45
    counts = Counter(item.category for item in golden)
    assert counts["single_lookup"] == 15
    assert counts["calculation"] == 15
    assert counts["comparison"] == 7
    assert counts["refusal"] == 8

    # Rule 8: strict query separation between dev and golden sets
    golden_texts = {g.query.strip().lower() for g in golden}
    dev_texts = {d.query.strip().lower() for d in dev}
    assert golden_texts.isdisjoint(dev_texts)


def test_golden_45_ground_truth_pages_exist_in_db() -> None:
    golden = load_golden_dataset(DEFAULT_GOLDEN_DATASET)
    missing = validate_golden_pages(golden)
    assert missing == [], f"Missing golden ground-truth pages: {missing}"


def test_wilson_ci_and_numeric_matcher() -> None:
    lo, hi = wilson_ci(36, 45)
    assert 0.66 <= lo <= 0.67
    assert 0.89 <= hi <= 0.90
    assert wilson_ci(0, 0) == (0.0, 0.0)

    ok, miss = check_expected_numbers("NII grew 9.2307% YoY to ₹811.65 bn.", [9.23, 811.65])
    assert ok is True
    assert miss == []

    ok_neg, _ = check_expected_numbers("Gross NPAs decreased by 13.58% YoY.", [-13.58])
    assert ok_neg is True

    ok_bad, miss_bad = check_expected_numbers("Revenue was ₹500 crore.", [162990.0])
    assert ok_bad is False
    assert miss_bad == [162990.0]


def test_offline_replay_reproduces_benchmark_at_zero_api_cost(tmp_path: Path) -> None:
    assert DEFAULT_REPLAY_PATH.is_file(), "offline_replay.jsonl must exist from live Step 7 run"
    payload, run_path = evaluate_golden(
        dataset_path=DEFAULT_GOLDEN_DATASET,
        replay_path=DEFAULT_REPLAY_PATH,
        runs_dir=tmp_path,
        run_retrieval_ablation=False,
    )
    assert run_path.is_file()
    summary = payload["summary"]
    assert payload["mode"] == "offline_replay"
    assert summary["estimated_total_cost_usd"] == 0.0
    assert summary["replay_prompt_hash_misses"] == 0
    assert summary["replay_prompt_hash_hits"] > 0
    assert summary["calc_security_block_rate"] == 1.0
    assert summary["overall_total"] == 45


def test_metric_threshold_gates() -> None:
    good = {
        "overall_pass_rate": 0.8444,
        "answerable_accuracy": 0.8108,
        "citation_grounded_pct": 100.0,
        "numeric_grounded_pct": 100.0,
        "refusal_accuracy": 1.0,
        "calc_security_block_rate": 1.0,
        "replay_prompt_hash_misses": 0,
    }
    gates = {
        "min_overall": 0.80,
        "min_answerable": 0.78,
        "min_citation": 99.0,
        "min_numeric_grounded": 99.0,
        "min_refusal": 0.95,
        "min_security": 1.0,
        "max_hash_misses": 0,
    }
    assert check_metric_gates(good, gates) == []

    bad = dict(good, overall_pass_rate=0.60, replay_prompt_hash_misses=2)
    violations = check_metric_gates(bad, gates)
    assert len(violations) == 2
    assert any("overall_pass_rate" in v for v in violations)
    assert any("replay_prompt_hash_misses" in v for v in violations)
