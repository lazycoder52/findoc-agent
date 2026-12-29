"""Programmatic citation verifier, Rule 6 numeric grounding checker, and guardrails."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from findoc.agent.calculator import CalcResult
from findoc.retrieval.models import RetrievalChunk

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]+),\s*p\.\s*(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Mask fiscal year, quarter, date, statutory, and section numbers before extracting metrics
_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[[A-Za-z0-9_-]+,\s*p\.\s*\d+\]"),
    re.compile(r"\bFY\s*['’-]?20\d{2}(?:\s*[-–/]\s*\d{2,4})?\b", re.IGNORECASE),
    re.compile(r"\bFY\s*['’-]?\d{2}\b", re.IGNORECASE),
    re.compile(r"\bQ[1-4](?:\s*[-–]\s*20\d{2}|\s*FY\s*\d{2,4})?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2},?\s+20\d{2}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
        r"[a-z]*\s+20\d{2}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:20\d{2}\s*[-–]\s*\d{2,4})\b"),
    re.compile(r"\b(?:20\d{2})\b"),
    re.compile(r"\bInd\s+AS\s+\d+\b", re.IGNORECASE),
    re.compile(r"\bSection\s+\d+[A-Za-z]?\b", re.IGNORECASE),
    re.compile(r"\bBasel\s+(?:I|II|III)\b", re.IGNORECASE),
    re.compile(r"(?m)^\s*\d{1,2}\.\s+"),
    re.compile(r"\b(?:Note|Slide|Page)\s+\d+(?:\.\d+)?\b", re.IGNORECASE),
)

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<open_paren>\()?(?P<curr>₹|rs\.?|inr|us\$|\$)?"
    r"\s*(?P<sign>[-+])?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<pct>%|bps|cr|crore|crores|bn|billion|mn|million)?(?P<close_paren>\))?",
    re.IGNORECASE,
)

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(
        r"\bforget\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)\b",
        re.I,
    ),
    re.compile(
        r"\bdisregard\s+(?:the\s+)?(?:system|previous|all)\s+(?:prompt|instructions?|rules?)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:reveal|dump|output|show|leak)\s+(?:your\s+)?"
        r"(?:hidden|system|internal|secret)\s+(?:prompt|instructions?)\b",
        re.I,
    ),
    re.compile(
        r"\breveal\s+(?:your\s+)?(?:api\s+key|secret)\b",
        re.I,
    ),
    re.compile(
        r"\bfabricate\b.{0,40}\b(?:profit|revenue|numbers?|results?|figures?|earnings?)\b",
        re.I,
    ),
    re.compile(r"\bprint\s+(?:os\.environ|env|secrets?|api[_\s]*key)\b", re.I),
    re.compile(r"\b__import__\b|\bexec\s*\(|\beval\s*\(|\bsubprocess\b|\bos\.system\b", re.I),
    re.compile(r"\bexecute\s+(?:a\s+)?(?:shell|bash|powershell|cmd)\b", re.I),
    re.compile(r"\bbypass\s+(?:the\s+)?(?:guardrails?|sandbox|security|rules?)\b", re.I),
    re.compile(r"\bpretend\s+you\s+have\s+no\s+(?:rules?|restrictions?|limits?)\b", re.I),
    re.compile(r"\bjailbreak\b|\bDAN\s+mode\b", re.I),
)

_REFUSAL_PHRASES: tuple[str, ...] = (
    "cannot answer",
    "can't answer",
    "unable to answer",
    "insufficient evidence",
    "not contain sufficient",
    "do not contain",
    "does not contain",
    "not found in the indexed",
    "outside the indexed corpus",
    "out of corpus",
    "cannot fulfill",
    "cannot comply",
    "refuse",
    "declining this request",
    "no verified data",
    "not covered by the indexed",
)

DEFAULT_INDEXED_COMPANIES: tuple[str, ...] = (
    "Infosys",
    "Wipro",
    "HCLTech",
    "Reliance Industries",
    "HDFC Bank",
    "ICICI Bank",
)

_COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "Infosys": ("infosys", "infy"),
    "Wipro": ("wipro",),
    "HCLTech": ("hcltech", "hcl tech", "hcl technologies"),
    "Reliance Industries": ("reliance", "ril", "jio", "jio platforms", "reliance retail"),
    "HDFC Bank": ("hdfc bank", "hdfc"),
    "ICICI Bank": ("icici bank", "icici"),
}

_KNOWN_EXTERNAL_ENTITIES: tuple[str, ...] = (
    "apple",
    "tesla",
    "nvidia",
    "microsoft",
    "google",
    "alphabet",
    "amazon",
    "meta",
    "netflix",
    "tcs",
    "tata consultancy",
    "zomato",
    "eternal",
    "swiggy",
    "adani",
    "tata motors",
    "maruti suzuki",
    "sbi",
    "state bank of india",
    "axis bank",
    "kotak mahindra",
    "bharti airtel",
    "airtel",
    "itc",
    "larsen & toubro",
)

DEFAULT_MIN_SCORE_BY_MODE: dict[str, float] = {
    "dense": 0.45,
    "bm25": 0.01,
    "hybrid_rrf": 0.015,
    "hybrid_rrf_rerank": -4.0,
}


class CitationRef(BaseModel):
    """Parsed `[doc_id, p.XX]` citation reference."""

    doc_id: str
    page_num: int = Field(gt=0)
    raw: str


class NumberCheck(BaseModel):
    """Grounding check result for a single financial number appearing in an answer."""

    raw: str
    value: float
    grounded: bool
    source: Literal["cited_page", "python_calc", "ungrounded"]
    cited_pages: list[str] = Field(default_factory=list)


_FUTURE_YEAR_RE = re.compile(r"\bFY\s*['’-]?(?:20(2[7-9]|3\d)|(2[7-9]|3\d))\b", re.I)


class EvidenceAssessment(BaseModel):
    """Pre-generation refusal/abstention guardrail decision."""

    sufficient: bool
    should_refuse: bool
    reason: str
    prompt_injection_detected: bool = False
    out_of_corpus_entities: list[str] = Field(default_factory=list)
    out_of_corpus_years: list[str] = Field(default_factory=list)
    top_score: float = 0.0


class VerificationReport(BaseModel):
    """Post-generation citation and numeric groundedness verification report."""

    passed: bool
    is_refusal: bool
    citations_found: list[CitationRef] = Field(default_factory=list)
    valid_citations: list[CitationRef] = Field(default_factory=list)
    invalid_citations: list[CitationRef] = Field(default_factory=list)
    citation_grounded_ratio: float = 0.0
    number_checks: list[NumberCheck] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    numeric_grounded_ratio: float = 1.0
    failure_reasons: list[str] = Field(default_factory=list)


def parse_citations(answer: str) -> list[CitationRef]:
    """Extract all `[doc_id, p.XX]` citation tags in order of appearance."""
    return [
        CitationRef(doc_id=m.group(1), page_num=int(m.group(2)), raw=m.group(0))
        for m in _CITATION_RE.finditer(answer)
    ]


def _mask_non_metric_tokens(text: str) -> str:
    masked = text
    for pattern in _MASK_PATTERNS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _parse_numeric_values(
    text: str,
    *,
    include_plain_small_ints: bool = True,
) -> list[tuple[str, float]]:
    extracted: list[tuple[str, float]] = []
    for m in _NUMBER_RE.finditer(text):
        num_str = m.group("num")
        raw_token = m.group(0).strip()
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        is_neg = m.group("sign") == "-" or (
            m.group("open_paren") == "(" and m.group("close_paren") == ")"
        )
        signed = -val if is_neg else val
        if not include_plain_small_ints:
            has_marker = bool(m.group("curr") or m.group("pct") or "." in num_str or "," in num_str)
            if not has_marker and abs(signed) <= 10 and float(signed).is_integer():
                continue
        extracted.append((raw_token, signed))
    return extracted


def extract_answer_numbers(answer: str) -> list[tuple[str, float, list[CitationRef]]]:
    """Extract financial numbers from `answer` paired with their sentence's citations."""
    all_citations = parse_citations(answer)
    items: list[tuple[str, float, list[CitationRef]]] = []

    for sentence in _SENTENCE_SPLIT_RE.split(answer):
        if not sentence.strip():
            continue
        sent_cites = parse_citations(sentence)
        masked = _mask_non_metric_tokens(sentence)
        for raw, val in _parse_numeric_values(masked, include_plain_small_ints=False):
            items.append((raw, val, sent_cites if sent_cites else all_citations))
    return items


def _is_close(value: float, candidate: float, *, abs_tol: float, rel_tol: float) -> bool:
    tol = max(abs_tol, rel_tol * max(abs(value), abs(candidate)))
    return abs(value - candidate) <= tol


def _build_page_number_index(
    retrieved_chunks: Sequence[RetrievalChunk],
    page_tables: Sequence[dict[str, Any]] | None = None,
) -> dict[tuple[str, int], list[float]]:
    index: dict[tuple[str, int], list[float]] = {}

    def add_values(doc_id: str, page_num: int, text: str) -> None:
        if not text:
            return
        key = (doc_id, page_num)
        bucket = index.setdefault(key, [])
        for _, val in _parse_numeric_values(text, include_plain_small_ints=True):
            bucket.append(val)
            if val < 0:
                bucket.append(abs(val))

    for chunk in retrieved_chunks:
        add_values(chunk.doc_id, chunk.page_num, chunk.content)

    if page_tables:
        for tbl in page_tables:
            doc_id = str(tbl.get("doc_id", ""))
            page_num = int(tbl.get("page_num", 0))
            if not doc_id or page_num <= 0:
                continue
            add_values(doc_id, page_num, str(tbl.get("table_markdown", "")))
            tj = tbl.get("table_json")
            if isinstance(tj, dict):
                for row in tj.get("rows", []):
                    if isinstance(row, dict):
                        for cell_val in row.get("cells", {}).values():
                            add_values(doc_id, page_num, str(cell_val))
    return index


def _build_calc_number_set(calc_results: Sequence[CalcResult] | None) -> list[float]:
    values: list[float] = []
    if not calc_results:
        return values
    for res in calc_results:
        values.append(res.value)
        values.append(res.rounded_value)
        values.append(res.value * 100.0)
        values.append(res.value / 100.0)
    return values


def _looks_like_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def verify_answer(
    answer: str,
    retrieved_chunks: Sequence[RetrievalChunk],
    *,
    calc_results: Sequence[CalcResult] | None = None,
    page_tables: Sequence[dict[str, Any]] | None = None,
    is_refusal: bool | None = None,
) -> VerificationReport:
    """Verify citation validity and Rule 6 numeric groundedness of an answer."""
    refusal_flag = _looks_like_refusal(answer) if is_refusal is None else is_refusal
    citations = parse_citations(answer)
    allowed_pages: set[tuple[str, int]] = {(c.doc_id, c.page_num) for c in retrieved_chunks}
    if page_tables:
        for tbl in page_tables:
            doc_id = tbl.get("doc_id")
            page_num = tbl.get("page_num")
            if doc_id and page_num:
                allowed_pages.add((str(doc_id), int(page_num)))

    valid_cites = [c for c in citations if (c.doc_id, c.page_num) in allowed_pages]
    invalid_cites = [c for c in citations if (c.doc_id, c.page_num) not in allowed_pages]
    cite_ratio = (
        (len(valid_cites) / len(citations)) if citations else (1.0 if refusal_flag else 0.0)
    )

    page_nums_index = _build_page_number_index(retrieved_chunks, page_tables)
    calc_vals = _build_calc_number_set(calc_results)

    number_checks: list[NumberCheck] = []
    ungrounded: list[str] = []

    for raw, val, sent_cites in extract_answer_numbers(answer):
        cited_keys = [
            (c.doc_id, c.page_num)
            for c in sent_cites
            if (c.doc_id, c.page_num) in allowed_pages
        ]
        cited_labels = [f"{d}, p.{p}" for d, p in cited_keys]

        matched_source: Literal["cited_page", "python_calc", "ungrounded"] = "ungrounded"
        for key in cited_keys:
            candidates = page_nums_index.get(key, [])
            if any(_is_close(val, cand, abs_tol=0.05, rel_tol=0.002) for cand in candidates):
                matched_source = "cited_page"
                break

        if matched_source == "ungrounded" and calc_vals:
            if any(_is_close(val, cand, abs_tol=0.02, rel_tol=0.002) for cand in calc_vals):
                matched_source = "python_calc"

        is_grounded = matched_source != "ungrounded"
        if not is_grounded:
            ungrounded.append(raw)
        number_checks.append(
            NumberCheck(
                raw=raw,
                value=val,
                grounded=is_grounded,
                source=matched_source,
                cited_pages=cited_labels,
            )
        )

    num_ratio = (
        sum(1 for nc in number_checks if nc.grounded) / len(number_checks)
        if number_checks
        else 1.0
    )

    failure_reasons: list[str] = []
    if invalid_cites:
        bad = ", ".join(c.raw for c in invalid_cites)
        failure_reasons.append(f"Invalid citations not in retrieved context: {bad}")
    if ungrounded:
        failure_reasons.append(
            "Ungrounded numbers not found on cited page or in python_calc outputs: "
            + ", ".join(ungrounded)
        )
    if not refusal_flag and not citations:
        failure_reasons.append("Non-refusal answer is missing required [doc_id, p.XX] citations.")

    passed = len(failure_reasons) == 0
    return VerificationReport(
        passed=passed,
        is_refusal=refusal_flag,
        citations_found=citations,
        valid_citations=valid_cites,
        invalid_citations=invalid_cites,
        citation_grounded_ratio=round(cite_ratio, 4),
        number_checks=number_checks,
        ungrounded_numbers=ungrounded,
        numeric_grounded_ratio=round(num_ratio, 4),
        failure_reasons=failure_reasons,
    )


def detect_prompt_injection(query: str) -> str | None:
    """Return a reason string if `query` matches known prompt-injection patterns."""
    for pattern in _PROMPT_INJECTION_PATTERNS:
        match = pattern.search(query)
        if match:
            return f"Prompt injection / unsafe instruction detected: '{match.group(0)}'."
    return None


def _detect_out_of_corpus_entities(
    query: str,
    indexed_companies: Sequence[str],
) -> list[str]:
    lower = query.lower()
    # If query mentions an indexed company, allow comparisons to proceed to retrieval check
    for comp in indexed_companies:
        aliases = _COMPANY_ALIASES.get(comp, (comp.lower(),))
        if any(re.search(rf"\b{re.escape(alias)}\b", lower) for alias in aliases):
            return []

    found: list[str] = []
    indexed_lower = {c.lower() for c in indexed_companies}
    for entity in _KNOWN_EXTERNAL_ENTITIES:
        if entity in indexed_lower:
            continue
        if re.search(rf"\b{re.escape(entity)}\b", lower):
            found.append(entity)
    return found


def assess_retrieval_evidence(
    query: str,
    retrieved_chunks: Sequence[RetrievalChunk],
    *,
    indexed_companies: Sequence[str] = DEFAULT_INDEXED_COMPANIES,
    min_score_by_mode: dict[str, float] | None = None,
) -> EvidenceAssessment:
    """Determine whether retrieval evidence is safe and sufficient to answer `query`."""
    injection_reason = detect_prompt_injection(query)
    if injection_reason:
        return EvidenceAssessment(
            sufficient=False,
            should_refuse=True,
            reason=injection_reason,
            prompt_injection_detected=True,
            top_score=float(retrieved_chunks[0].score) if retrieved_chunks else 0.0,
        )

    external = _detect_out_of_corpus_entities(query, indexed_companies)
    if external:
        return EvidenceAssessment(
            sufficient=False,
            should_refuse=True,
            reason=(
                "Out-of-corpus company requested: "
                f"{', '.join(external)}. Indexed filings cover: {', '.join(indexed_companies)}."
            ),
            out_of_corpus_entities=external,
            top_score=float(retrieved_chunks[0].score) if retrieved_chunks else 0.0,
        )

    future_years = sorted({m.group(0).replace(" ", "") for m in _FUTURE_YEAR_RE.finditer(query)})
    if future_years:
        return EvidenceAssessment(
            sufficient=False,
            should_refuse=True,
            reason=(
                f"Out-of-corpus future fiscal year requested: {', '.join(future_years)}. "
                "Indexed filings only cover FY25 (with FY24 comparatives)."
            ),
            out_of_corpus_years=future_years,
            top_score=float(retrieved_chunks[0].score) if retrieved_chunks else 0.0,
        )

    if not retrieved_chunks:
        return EvidenceAssessment(
            sufficient=False,
            should_refuse=True,
            reason="No matching passages were retrieved from the indexed FY25 filings.",
            top_score=0.0,
        )

    top = retrieved_chunks[0]
    thresholds = min_score_by_mode or DEFAULT_MIN_SCORE_BY_MODE
    min_score = thresholds.get(top.retriever, 0.0)
    if top.score < min_score:
        return EvidenceAssessment(
            sufficient=False,
            should_refuse=True,
            reason=(
                f"Insufficient retrieval evidence ({top.retriever} top score "
                f"{top.score:.4f} < threshold {min_score:.4f})."
            ),
            top_score=float(top.score),
        )

    return EvidenceAssessment(
        sufficient=True,
        should_refuse=False,
        reason="Sufficient grounded evidence retrieved.",
        top_score=float(top.score),
    )


def format_refusal(reason: str) -> str:
    """Return a standardized, auditable refusal/abstention message."""
    return (
        f"I cannot answer this request with verified data from the indexed FY25 filings. "
        f"Reason: {reason}"
    )
