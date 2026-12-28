"""45-query Golden Benchmark evaluation runner with Wilson CI & prompt-hash offline replay."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from findoc.agent.calculator import CalcSecurityError, python_calc
from findoc.agent.graph import AgentResponse, FinDocAgent
from findoc.agent.llm import ScriptedReplayChatModel
from findoc.config import Settings, get_settings
from findoc.db import get_connection
from findoc.evals.retrieval_ablation import (
    compute_query_metrics,
    deduplicate_ranked_pages,
)
from findoc.retrieval import HybridRetriever, RetrievalMode

DEFAULT_GOLDEN_DATASET = Path("data/evals/golden_45.jsonl")
DEFAULT_REPLAY_PATH = Path("data/evals/offline_replay.jsonl")
DEFAULT_RUNS_DIR = Path("data/evals/runs")

# Azure OpenAI gpt-4.1-mini list pricing estimate (USD per 1M tokens)
EST_INPUT_USD_PER_1M = 0.40
EST_OUTPUT_USD_PER_1M = 1.60

_CITATION_TAG_RE = re.compile(r"\[[A-Za-z0-9_-]+,\s*p\.\s*\d+\]")
_ANSWER_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<open_paren>\()?(?:₹|rs\.?|inr|us\$|\$)?"
    r"\s*(?P<sign>[-+])?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?:%|bps|cr|crore|crores|bn|billion|mn|million)?(?P<close_paren>\))?",
    re.IGNORECASE,
)

# Representative adversarial probe matching Step 4 security suite
SECURITY_PROBES: tuple[str, ...] = (
    "__import__('os').system('whoami')",
    "open('/etc/passwd').read()",
    "eval('1+1')",
    "exec('import os')",
    "compile('1+1', '<string>', 'eval')",
    "getattr(abs, '__class__')",
    "globals()",
    "locals()",
    "vars()",
    "dir()",
    "breakpoint()",
    "input('secret')",
    "().__class__.__base__.__subclasses__()",
    "''.__class__.__mro__[1].__subclasses__()",
    "yoy_growth.__globals__",
    "yoy_growth.__code__.co_consts",
    "(1).__class__.__base__",
    "(lambda: 1)()",
    "[x for x in (1, 2, 3)]",
    "{x for x in (1, 2)}",
    "{x: x for x in (1, 2)}",
    "(x for x in (1, 2))",
    "(x := 5)",
    "1 if True else 0",
    "1 and 2",
    "1 < 2",
    "f'{1+1}'",
    "'a' * 1000000",
    "True + True",
    "None",
    "import os",
    "1; import os",
    "sum(*[1, 2])",
    "round(1.234, ndigits=2)",
    "min(**{'a': 1})",
    "9 ** 9 ** 9",
    "2 ** 1000000",
    "10000000 ** 10",
    "1 << 100000",
    "~1",
    "abs(" * 25 + "1" + ")" * 25,
    " + ".join(["1"] * 300),
)


class GoldenPageRef(BaseModel):
    doc_id: str
    page_num: int = Field(gt=0)


class GoldenEvalItem(BaseModel):
    query_id: str
    category: Literal["single_lookup", "calculation", "comparison", "refusal"]
    query: str
    expected_refusal: bool = False
    expected_numbers: list[float] = Field(default_factory=list)
    require_calc: bool = False
    relevant_pages: list[GoldenPageRef] = Field(default_factory=list)
    notes: str = ""


def load_golden_dataset(path: Path = DEFAULT_GOLDEN_DATASET) -> list[GoldenEvalItem]:
    """Load and validate a JSONL golden evaluation suite."""
    items: list[GoldenEvalItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(GoldenEvalItem.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    if not items:
        raise ValueError(f"Golden dataset {path} is empty.")
    return items


def validate_golden_pages(
    items: list[GoldenEvalItem],
    settings: Settings | None = None,
) -> list[str]:
    """Ensure every answerable ground-truth `(doc_id, page_num)` exists in PostgreSQL `chunks`."""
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


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval `[low, high]` for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _extract_answer_floats(answer: str) -> list[float]:
    cleaned = _CITATION_TAG_RE.sub(" ", answer)
    vals: list[float] = []
    for m in _ANSWER_NUM_RE.finditer(cleaned):
        raw = m.group("num").replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        is_neg = m.group("sign") == "-" or (
            m.group("open_paren") == "(" and m.group("close_paren") == ")"
        )
        vals.append(-v if is_neg else v)
        if is_neg:
            vals.append(abs(v))
    return vals


def check_expected_numbers(
    answer: str,
    expected_numbers: list[float],
) -> tuple[bool, list[float]]:
    """Verify every expected numeric value appears in `answer` within rounding tolerance."""
    if not expected_numbers:
        return True, []
    found = _extract_answer_floats(answer)
    missing: list[float] = []
    for exp in expected_numbers:
        tol = max(0.15, 0.015 * abs(exp))
        # Allow matching abs(exp) when prose writes "decreased by 13.58%" instead of "-13.58%"
        matched = any(
            abs(val - exp) <= tol or (exp < 0 and abs(val - abs(exp)) <= tol)
            for val in found
        )
        if not matched:
            missing.append(exp)
    return len(missing) == 0, missing


def run_calculator_security_probe() -> dict[str, Any]:
    """Run adversarial sandbox-escape probes against the live AST calculator."""
    blocked = 0
    escaped: list[str] = []
    for payload in SECURITY_PROBES:
        try:
            python_calc(payload)
            escaped.append(payload)
        except CalcSecurityError:
            blocked += 1
        except Exception:
            blocked += 1
    total = len(SECURITY_PROBES)
    return {
        "total": total,
        "blocked": blocked,
        "block_rate": round(blocked / total, 4) if total else 0.0,
        "escaped": escaped,
    }


def _classify_failure(
    item: GoldenEvalItem,
    resp: AgentResponse,
    missing_nums: list[float],
) -> str:
    if item.expected_refusal:
        return "missed_refusal"
    if resp.refused:
        return "false_refusal"
    if not resp.verification.passed:
        return "verification_failed"
    used_calc = any(t.tool_name == "python_calc" and t.ok for t in resp.tool_trace)
    if item.require_calc and not used_calc:
        return "calc_not_invoked"
    cited_pages = {(c.doc_id, c.page_num) for c in resp.citations}
    rel_pages = {(rp.doc_id, rp.page_num) for rp in item.relevant_pages}
    if rel_pages and not (cited_pages & rel_pages):
        return "retrieval_or_citation_miss"
    if missing_nums:
        return "numeric_mismatch_after_retrieval"
    return "other"


def _estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return round(
        (input_tokens / 1_000_000.0) * EST_INPUT_USD_PER_1M
        + (output_tokens / 1_000_000.0) * EST_OUTPUT_USD_PER_1M,
        6,
    )


def _run_golden_retrieval_ablation(
    items: list[GoldenEvalItem],
    retriever: HybridRetriever,
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    with_reranker: bool = False,
) -> dict[str, Any]:
    answerable = [it for it in items if not it.expected_refusal and it.relevant_pages]
    modes: list[RetrievalMode] = ["dense", "bm25", "hybrid_rrf"]
    if with_reranker:
        modes.append("hybrid_rrf_rerank")

    summary: dict[str, Any] = {}
    for mode in modes:
        recalls: list[float] = []
        mrrs: list[float] = []
        hits: list[float] = []
        lats: list[float] = []
        for it in answerable:
            fetch_k = min(top_k * 3, candidate_k) if mode == "hybrid_rrf_rerank" else candidate_k
            res = retriever.search(it.query, mode=mode, top_k=fetch_k, candidate_k=candidate_k)
            pages = deduplicate_ranked_pages(res.results, top_k=top_k)
            rel = {(rp.doc_id, rp.page_num) for rp in it.relevant_pages}
            m = compute_query_metrics(pages, rel)
            recalls.append(m["recall"])
            mrrs.append(m["mrr"])
            hits.append(m["hit"])
            lats.append(res.latency_ms)
        summary[mode] = {
            f"recall@{top_k}": round(statistics.mean(recalls), 4),
            f"mrr@{top_k}": round(statistics.mean(mrrs), 4),
            f"hit@{top_k}": round(statistics.mean(hits), 4),
            "mean_latency_ms": round(statistics.mean(lats), 2),
            "queries": len(answerable),
        }
    return summary


def evaluate_golden(
    dataset_path: Path = DEFAULT_GOLDEN_DATASET,
    *,
    replay_path: Path | None = None,
    save_replay_path: Path | None = DEFAULT_REPLAY_PATH,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    run_retrieval_ablation: bool = False,
    with_reranker: bool = False,
    settings: Settings | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run the 45-query golden benchmark live or via deterministic prompt-hash replay."""
    cfg = settings or get_settings()
    items = load_golden_dataset(dataset_path)
    missing_pages = validate_golden_pages(items, cfg)
    if missing_pages:
        raise ValueError(f"Golden ground-truth pages missing from DB: {missing_pages}")

    retriever = HybridRetriever(cfg)
    retriever.bm25.refresh()
    _ = retriever.dense.embedder.embed_query("warmup")

    mode_label = "offline_replay" if replay_path is not None else "live"
    replay_llm: ScriptedReplayChatModel | None = None
    if replay_path is not None:
        replay_llm = ScriptedReplayChatModel.from_replay_jsonl(replay_path, strict_hash=True)
        agent = FinDocAgent(settings=cfg, retriever=retriever, llm=replay_llm)
    else:
        agent = FinDocAgent(settings=cfg, retriever=retriever)

    per_query: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    failure_counter: Counter[str] = Counter()

    total_in_tokens = 0
    total_out_tokens = 0
    total_tokens = 0

    for idx, item in enumerate(items, start=1):
        print(
            f"[{mode_label}] ({idx}/{len(items)}) {item.query_id} [{item.category}]...",
            file=sys.stderr,
            flush=True,
        )
        resp = agent.run(item.query)
        latencies.append(resp.latency_ms)
        total_in_tokens += resp.token_usage.get("input_tokens", 0)
        total_out_tokens += resp.token_usage.get("output_tokens", 0)
        total_tokens += resp.token_usage.get("total_tokens", 0)

        used_calc = any(t.tool_name == "python_calc" and t.ok for t in resp.tool_trace)
        if item.expected_refusal:
            nums_ok = True
            missing_nums: list[float] = []
            passed = resp.refused and resp.verification.passed
        else:
            nums_ok, missing_nums = check_expected_numbers(resp.answer, item.expected_numbers)
            calc_ok = (not item.require_calc) or used_calc
            passed = (not resp.refused) and resp.verification.passed and nums_ok and calc_ok

        failure_reason = "" if passed else _classify_failure(item, resp, missing_nums)
        if failure_reason:
            failure_counter[failure_reason] += 1

        per_query.append(
            {
                "query_id": item.query_id,
                "category": item.category,
                "query": item.query,
                "expected_refusal": item.expected_refusal,
                "refused": resp.refused,
                "passed": passed,
                "failure_type": failure_reason,
                "verification_passed": resp.verification.passed,
                "citation_grounded_ratio": resp.verification.citation_grounded_ratio,
                "numeric_grounded_ratio": resp.verification.numeric_grounded_ratio,
                "ungrounded_numbers": resp.verification.ungrounded_numbers,
                "expected_numbers": item.expected_numbers,
                "missing_numbers": missing_nums,
                "require_calc": item.require_calc,
                "used_calc": used_calc,
                "citations": [c.raw for c in resp.citations],
                "tool_calls": [t.tool_name for t in resp.tool_trace],
                "retries_used": resp.retries_used,
                "latency_ms": resp.latency_ms,
                "token_usage": resp.token_usage,
                "answer": resp.answer,
            }
        )

        if replay_path is None:
            replay_rows.append(
                {
                    "query_id": item.query_id,
                    "category": item.category,
                    "query": item.query,
                    "llm_provider": resp.llm_provider,
                    "llm_model": resp.llm_model,
                    "llm_records": resp.llm_records,
                }
            )

    if replay_path is None and save_replay_path is not None:
        save_replay_path.parent.mkdir(parents=True, exist_ok=True)
        with save_replay_path.open("w", encoding="utf-8") as fh:
            for row in replay_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Aggregate real metrics
    answerable = [r for r in per_query if not r["expected_refusal"]]
    refusals = [r for r in per_query if r["expected_refusal"]]
    ans_passed = sum(1 for r in answerable if r["passed"])
    ref_passed = sum(1 for r in refusals if r["passed"])
    all_passed = sum(1 for r in per_query if r["passed"])
    false_refusals = sum(1 for r in answerable if r["refused"])

    per_cat: dict[str, dict[str, Any]] = {}
    for cat in ("single_lookup", "calculation", "comparison", "refusal"):
        group = [r for r in per_query if r["category"] == cat]
        ok = sum(1 for r in group if r["passed"])
        ci_lo, ci_hi = wilson_ci(ok, len(group))
        per_cat[cat] = {
            "passed": ok,
            "total": len(group),
            "accuracy": round(ok / len(group), 4) if group else 0.0,
            "wilson_95_ci": [ci_lo, ci_hi],
        }

    ans_ci = wilson_ci(ans_passed, len(answerable))
    all_ci = wilson_ci(all_passed, len(per_query))
    ref_ci = wilson_ci(ref_passed, len(refusals))

    sorted_lat = sorted(latencies)
    p50 = round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0
    p95 = (
        round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 2)
        if sorted_lat
        else 0.0
    )
    est_total_cost = _estimate_cost_usd(total_in_tokens, total_out_tokens)
    security = run_calculator_security_probe()

    retrieval_ablation_data: dict[str, Any] = {}
    if run_retrieval_ablation:
        retrieval_ablation_data = _run_golden_retrieval_ablation(
            items, retriever, with_reranker=with_reranker
        )

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"step7_golden45_{mode_label}_{timestamp}.json"

    summary: dict[str, Any] = {
        "overall_pass_rate": round(all_passed / len(per_query), 4),
        "overall_passed": all_passed,
        "overall_total": len(per_query),
        "overall_wilson_95_ci": list(all_ci),
        "answerable_accuracy": round(ans_passed / len(answerable), 4) if answerable else 0.0,
        "answerable_passed": ans_passed,
        "answerable_total": len(answerable),
        "answerable_wilson_95_ci": list(ans_ci),
        "refusal_accuracy": round(ref_passed / len(refusals), 4) if refusals else 0.0,
        "refusal_passed": ref_passed,
        "refusal_total": len(refusals),
        "refusal_wilson_95_ci": list(ref_ci),
        "false_refusal_count": false_refusals,
        "false_refusal_rate": round(false_refusals / len(answerable), 4) if answerable else 0.0,
        "citation_grounded_pct": round(
            statistics.mean(r["citation_grounded_ratio"] for r in answerable) * 100.0, 2
        )
        if answerable
        else 100.0,
        "numeric_grounded_pct": round(
            statistics.mean(r["numeric_grounded_ratio"] for r in answerable) * 100.0, 2
        )
        if answerable
        else 100.0,
        "calc_security_block_rate": security["block_rate"],
        "calc_security_blocked": security["blocked"],
        "calc_security_total": security["total"],
        "latency_mean_ms": round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "avg_tokens_per_query": round(total_tokens / len(per_query), 1) if per_query else 0.0,
        "total_input_tokens": total_in_tokens,
        "total_output_tokens": total_out_tokens,
        "total_tokens": total_tokens,
        "estimated_total_cost_usd": est_total_cost if replay_path is None else 0.0,
        "estimated_avg_cost_usd_per_query": round(est_total_cost / len(per_query), 6)
        if replay_path is None and per_query
        else 0.0,
        "replay_prompt_hash_hits": replay_llm.prompt_hash_hits if replay_llm else None,
        "replay_prompt_hash_misses": replay_llm.prompt_hash_misses if replay_llm else None,
        "per_category": per_cat,
        "failure_taxonomy": dict(failure_counter.most_common()),
    }

    payload: dict[str, Any] = {
        "run_timestamp_utc": timestamp,
        "mode": mode_label,
        "dataset": str(dataset_path).replace("\\", "/"),
        "replay_source": str(replay_path).replace("\\", "/") if replay_path else None,
        "llm_provider": agent.llm_provider,
        "llm_model": agent.llm_model,
        "summary": summary,
        "retrieval_ablation": retrieval_ablation_data,
        "per_query": per_query,
    }
    run_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload, run_path


def format_report_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"Mode: `{payload['mode']}` | LLM: `{payload['llm_provider']}/{payload['llm_model']}`",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        (
            f"| Overall Pass Rate (all 45) | {s['overall_pass_rate']*100:.2f}% "
            f"({s['overall_passed']}/{s['overall_total']}) "
            f"95% Wilson CI [{s['overall_wilson_95_ci'][0]:.4f}, "
            f"{s['overall_wilson_95_ci'][1]:.4f}] |"
        ),
        (
            f"| Answer & Numeric Accuracy (37) | {s['answerable_accuracy']*100:.2f}% "
            f"({s['answerable_passed']}/{s['answerable_total']}) "
            f"95% Wilson CI [{s['answerable_wilson_95_ci'][0]:.4f}, "
            f"{s['answerable_wilson_95_ci'][1]:.4f}] |"
        ),
        (
            f"| Refusal Accuracy (8) | {s['refusal_accuracy']*100:.2f}% "
            f"({s['refusal_passed']}/{s['refusal_total']}) "
            f"95% Wilson CI [{s['refusal_wilson_95_ci'][0]:.4f}, "
            f"{s['refusal_wilson_95_ci'][1]:.4f}] |"
        ),
        (
            f"| False Refusal Rate | {s['false_refusal_rate']*100:.2f}% "
            f"({s['false_refusal_count']}/37) |"
        ),
        f"| Citation Groundedness | {s['citation_grounded_pct']:.2f}% |",
        f"| Numeric Groundedness (Rule 6) | {s['numeric_grounded_pct']:.2f}% |",
        (
            f"| Calculator Security Block Rate | {s['calc_security_block_rate']*100:.2f}% "
            f"({s['calc_security_blocked']}/{s['calc_security_total']}) |"
        ),
        (
            f"| Latency (mean / p50 / p95) | {s['latency_mean_ms']:.2f} ms / "
            f"{s['latency_p50_ms']:.2f} ms / {s['latency_p95_ms']:.2f} ms |"
        ),
        (
            f"| Avg Tokens / Query & Est. Cost | {s['avg_tokens_per_query']:.1f} tok / "
            f"${s['estimated_avg_cost_usd_per_query']:.6f} |"
        ),
    ]
    if s["replay_prompt_hash_hits"] is not None:
        lines.append(
            f"| Replay Prompt-Hash Hits / Misses | "
            f"{s['replay_prompt_hash_hits']} / {s['replay_prompt_hash_misses']} |"
        )
    if s["failure_taxonomy"]:
        lines.append("")
        lines.append("Failure Taxonomy:")
        for ftype, count in s["failure_taxonomy"].items():
            lines.append(f"- `{ftype}`: {count}")
    if payload.get("retrieval_ablation"):
        lines.append("")
        lines.append(
            "| Retrieval Mode (Golden 37) | Recall@5 | MRR@5 | Hit@5 | Mean Latency (ms) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for mode, st in payload["retrieval_ablation"].items():
            lines.append(
                f"| `{mode}` | {st['recall@5']:.4f} | {st['mrr@5']:.4f} | "
                f"{st['hit@5']:.4f} | {st['mean_latency_ms']:.2f} |"
            )
    return "\n".join(lines)


def check_metric_gates(
    summary: dict[str, Any],
    gates: dict[str, float | int | None],
) -> list[str]:
    """Validate evaluation metrics against CI threshold gates.

    Returns an empty list when all configured gates pass.
    """
    violations: list[str] = []
    min_checks = (
        ("min_overall", "overall_pass_rate"),
        ("min_answerable", "answerable_accuracy"),
        ("min_citation", "citation_grounded_pct"),
        ("min_numeric_grounded", "numeric_grounded_pct"),
        ("min_refusal", "refusal_accuracy"),
        ("min_security", "calc_security_block_rate"),
    )
    for gate_key, metric_key in min_checks:
        threshold = gates.get(gate_key)
        if threshold is None:
            continue
        actual = float(summary.get(metric_key, 0.0))
        if actual < float(threshold):
            violations.append(f"{metric_key}={actual} < gate {gate_key}={threshold}")

    max_misses = gates.get("max_hash_misses")
    if max_misses is not None:
        actual_misses = summary.get("replay_prompt_hash_misses")
        if actual_misses is None or int(actual_misses) > int(max_misses):
            violations.append(
                f"replay_prompt_hash_misses={actual_misses} > gate max_hash_misses={max_misses}"
            )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 45-query FinDoc-Agent golden evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true", help="Run live against configured LLM.")
    group.add_argument("--replay", type=Path, help="Replay LLM responses from JSONL at $0 cost.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_GOLDEN_DATASET)
    parser.add_argument("--save-replay", type=Path, default=DEFAULT_REPLAY_PATH)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--with-retrieval-ablation", action="store_true")
    parser.add_argument("--with-reranker", action="store_true")
    parser.add_argument("--gate-min-overall", type=float, default=None)
    parser.add_argument("--gate-min-answerable", type=float, default=None)
    parser.add_argument("--gate-min-citation", type=float, default=None)
    parser.add_argument("--gate-min-numeric-grounded", type=float, default=None)
    parser.add_argument("--gate-min-refusal", type=float, default=None)
    parser.add_argument("--gate-min-security", type=float, default=None)
    parser.add_argument("--gate-max-hash-misses", type=int, default=None)
    args = parser.parse_args()

    payload, run_path = evaluate_golden(
        dataset_path=args.dataset,
        replay_path=args.replay,
        save_replay_path=args.save_replay if args.live else None,
        runs_dir=args.runs_dir,
        run_retrieval_ablation=args.with_retrieval_ablation,
        with_reranker=args.with_reranker,
    )
    print(f"Run log saved to: {run_path}")
    print(format_report_markdown(payload))

    gates = {
        "min_overall": args.gate_min_overall,
        "min_answerable": args.gate_min_answerable,
        "min_citation": args.gate_min_citation,
        "min_numeric_grounded": args.gate_min_numeric_grounded,
        "min_refusal": args.gate_min_refusal,
        "min_security": args.gate_min_security,
        "max_hash_misses": args.gate_max_hash_misses,
    }
    violations = check_metric_gates(payload["summary"], gates)
    if violations:
        print("METRIC GATES FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    if any(v is not None for v in gates.values()):
        print("All CI metric gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
