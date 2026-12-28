"""Structure-aware financial PDF parser (PyMuPDF text/layout + pdfplumber tables)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from findoc.ingest.corpus import compute_sha256
from findoc.ingest.models import CorpusDocument, DocumentChunk, ExtractedTable, ParsedDocument

_STATEMENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cash_flow",
        re.compile(
            r"\b(statement\s+of\s+cash\s+flows?|cash\s+flow\s+statement|"
            r"cash\s+flows?\s+from\s+operating\s+activities|free\s+cash\s+flow)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "balance_sheet",
        re.compile(
            r"\b(balance\s+sheet|statement\s+of\s+assets\s+and\s+liabilities|"
            r"total\s+equity\s+and\s+liabilities|equity\s+and\s+liabilities|"
            r"non-current\s+assets|shareholders['’]?\s+funds)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "income_statement",
        re.compile(
            r"\b(statement\s+of\s+profit\s+and\s+loss|consolidated\s+statement\s+of\s+"
            r"comprehensive\s+income|income\s+statement|profit\s+&\s+loss|"
            r"revenue\s+from\s+operations|earnings\s+per\s+(?:equity\s+)?share|"
            r"net\s+interest\s+income|profit\s+after\s+tax|operating\s+profit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asset_quality",
        re.compile(
            r"\b(gross\s+npa|net\s+npa|non-performing\s+assets?|provision\s+coverage|"
            r"slippages?|capital\s+adequacy|crar|cet[\s-]*1|basel\s+iii)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "segment",
        re.compile(
            r"\b(segment\s+(?:information|results|revenue|performance|reporting)|"
            r"operating\s+segments?|business\s+segments?|geographical\s+segments?|"
            r"vertical\s+wise|o2c|retail\s+segment|digital\s+services)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "kpi",
        re.compile(
            r"\b(key\s+(?:financial\s+)?(?:metrics|highlights|ratios|indicators)|"
            r"financial\s+highlights|fact\s+sheet|margin\s+walk|headcount|attrition|"
            r"utilization|order\s+book|tcv|casa\s+ratio|nim|roe|roa)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "notes",
        re.compile(
            r"\b(notes\s+(?:forming\s+part\s+of|to)\s+(?:the\s+)?(?:consolidated\s+)?financial|"
            r"significant\s+accounting\s+policies|contingent\s+liabilities|"
            r"related\s+party\s+transactions?)\b",
            re.IGNORECASE,
        ),
    ),
)

_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "INR_crore",
        re.compile(
            r"(?:₹|rs\.?|inr)\s*(?:in\s*)?(?:crores?|cr\.?)"
            r"|\(\s*(?:₹|rs\.?|inr)\s*crores?\s*\)"
            r"|\bcrores?\s*\(\s*(?:₹|rs\.?|inr)\s*\)"
            r"|\bin\s*₹\s*crore",
            re.IGNORECASE,
        ),
    ),
    (
        "INR_billion",
        re.compile(r"(?:₹|rs\.?|inr)\s*(?:in\s*)?(?:billions?|bn\.?)", re.IGNORECASE),
    ),
    (
        "INR_million",
        re.compile(r"(?:₹|rs\.?|inr)\s*(?:in\s*)?(?:millions?|mn\.?)", re.IGNORECASE),
    ),
    (
        "INR_lakh",
        re.compile(r"(?:₹|rs\.?|inr)\s*(?:in\s*)?(?:lakhs?|lacs?)", re.IGNORECASE),
    ),
    (
        "USD_billion",
        re.compile(r"(?:us\$|\$|usd)\s*(?:in\s*)?(?:billions?|bn\.?)", re.IGNORECASE),
    ),
    (
        "USD_million",
        re.compile(r"(?:us\$|\$|usd)\s*(?:in\s*)?(?:millions?|mn\.?)", re.IGNORECASE),
    ),
    (
        "percent",
        re.compile(r"\(\s*%\s*\)|\bin\s+%\b|\bpercentage\b", re.IGNORECASE),
    ),
)

_SECTION_HINT_RE = re.compile(
    r"^(?:consolidated\s+|standalone\s+)?(?:"
    r"statement\s+of\s+profit\s+and\s+loss|statement\s+of\s+comprehensive\s+income|"
    r"balance\s+sheet|statement\s+of\s+cash\s+flows?|cash\s+flow\s+statement|"
    r"segment\s+(?:information|results|performance)|financial\s+highlights|"
    r"asset\s+quality|capital\s+adequacy|notes\s+to\s+.*|fact\s+sheet|"
    r"revenue\s+by\s+.*|income\s+statement|key\s+metrics"
    r")",
    re.IGNORECASE,
)

_NUMERIC_CELL_RE = re.compile(r"^-?[\(\s₹$]*\d[\d,.\s]*\)?%?$")
_HAS_DIGIT_RE = re.compile(r"\d")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{2,}")

_TEXT_STRATEGY_TABLE_SETTINGS: dict[str, Any] = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "snap_tolerance": 3,
    "intersection_tolerance": 5,
}


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ").replace("\n", " ")
    return _WS_RE.sub(" ", text).strip()


def _is_numeric_like(cell: str) -> bool:
    cleaned = cell.strip()
    if not cleaned or cleaned in {"-", "--", "—", "–", "nil", "NA", "N/A"}:
        return False
    return bool(_NUMERIC_CELL_RE.match(cleaned))


def _dedupe_headers(raw_headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, hdr in enumerate(raw_headers):
        base = hdr.strip() or f"col_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        result.append(base if count == 1 else f"{base}_{count}")
    return result


def infer_statement_type(section: str, page_text: str, table_text: str) -> str:
    """Classify a financial table's statement type from section, table, and page text."""
    for source in (section, table_text, page_text[:1800]):
        if not source:
            continue
        for label, pattern in _STATEMENT_PATTERNS:
            if pattern.search(source):
                return label
    return "unknown"


def infer_unit(page_text: str, table_text: str) -> str:
    """Detect the dominant monetary or percentage unit reported for a table."""
    for source in (table_text[:1200], page_text[:2000]):
        if not source:
            continue
        for label, pattern in _UNIT_PATTERNS:
            if pattern.search(source):
                return label
    return "unknown"


def infer_period(page_text: str, headers: list[str], default_fiscal_year: str) -> str:
    """Infer reporting period signature from headers or page context."""
    joined_headers = " | ".join(headers)
    fy_matches = sorted(
        {
            f"FY{m.group(1)[-2:]}"
            for m in re.finditer(r"\bFY\s*['’-]?(\d{2}|\d{4})\b", joined_headers, re.I)
        }
    )
    q_matches = sorted(
        {
            f"Q{m.group(1)}_FY{m.group(2)[-2:]}"
            for m in re.finditer(r"\bQ([1-4])\s*FY\s*['’-]?(\d{2}|\d{4})\b", joined_headers, re.I)
        }
    )
    if q_matches:
        return "_vs_".join(reversed(q_matches[-2:]))
    if len(fy_matches) >= 2:
        return "_vs_".join(reversed(fy_matches[-2:]))
    if fy_matches:
        return fy_matches[0]

    march_dates = sorted(
        {
            f"March_31_{m.group(1)}"
            for m in re.finditer(
                r"\b(?:March\s*31,?\s*|31\.03\.|31-03-)(20\d{2})\b", joined_headers, re.I
            )
        }
    )
    if len(march_dates) >= 2:
        return "_vs_".join(reversed(march_dates[-2:]))
    if march_dates:
        return march_dates[0]

    page_q = re.search(r"\bQ([1-4])\s*FY\s*['’-]?(\d{2}|\d{4})\b", page_text[:1500], re.I)
    if page_q:
        return f"Q{page_q.group(1)}_FY{page_q.group(2)[-2:]}"

    return default_fiscal_year


def normalize_table_grid(
    raw_rows: list[list[str | None]],
    *,
    min_rows: int = 2,
    min_cols: int = 2,
    max_cols: int = 20,
    min_fill_ratio: float = 0.20,
    require_numeric: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Clean a raw extracted table grid and reject empty or malformed grids."""
    cleaned_rows: list[list[str]] = []
    for row in raw_rows:
        if not row:
            continue
        cleaned = [_clean_cell(c) for c in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return [], []

    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]

    # Drop completely empty columns
    keep_cols = [c for c in range(width) if any(row[c] for row in padded)]
    if len(keep_cols) < min_cols or len(keep_cols) > max_cols:
        return [], []

    compacted = [[row[c] for c in keep_cols] for row in padded]
    if len(compacted) < min_rows:
        return [], []

    total_cells = len(compacted) * len(compacted[0])
    filled_cells = sum(1 for row in compacted for cell in row if cell)
    if total_cells == 0 or (filled_cells / total_cells) < min_fill_ratio:
        return [], []

    # First row is header unless the very first row looks purely numeric
    headers = _dedupe_headers(compacted[0])
    data_rows = compacted[1:]
    if not data_rows:
        return [], []

    numeric_cells = sum(1 for row in data_rows for cell in row if _is_numeric_like(cell))
    has_any_digit = any(_HAS_DIGIT_RE.search(cell) for row in data_rows for cell in row)
    if require_numeric and numeric_cells < 2:
        return [], []
    if not has_any_digit and len(data_rows) < 3:
        return [], []

    return headers, data_rows


def _escape_md_cell(cell: str) -> str:
    return cell.replace("|", "\\|").strip()


def format_table_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Format a normalized table grid as GitHub-Flavored Markdown."""
    if not headers:
        return ""
    header_line = "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_escape_md_cell(c) for c in row) + " |" for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def build_table_json(
    headers: list[str],
    rows: list[list[str]],
    statement_type: str,
    unit: str,
    period: str,
) -> dict[str, Any]:
    """Build structured cell-level provenance JSON for a financial table."""
    structured_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        cells = {headers[col_i]: row[col_i] for col_i in range(len(headers))}
        structured_rows.append(
            {
                "row_index": idx,
                "row_label": row[0] if row else "",
                "cells": cells,
                "raw_cells": row,
            }
        )
    return {
        "statement_type": statement_type,
        "unit": unit,
        "period": period,
        "headers": headers,
        "rows": structured_rows,
        "n_rows": len(rows),
        "n_cols": len(headers),
    }


def split_table_markdown(
    headers: list[str],
    rows: list[list[str]],
    max_chars: int = 2400,
) -> list[str]:
    """Split oversized Markdown tables into chunks while repeating header rows."""
    if not headers or not rows:
        return []
    header_block = "\n".join(
        [
            "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
    )
    chunks: list[str] = []
    current_lines: list[str] = [header_block]
    current_len = len(header_block)

    for row in rows:
        row_line = "| " + " | ".join(_escape_md_cell(c) for c in row) + " |"
        added_len = len(row_line) + 1
        if len(current_lines) > 1 and (current_len + added_len) > max_chars:
            chunks.append("\n".join(current_lines))
            current_lines = [header_block, row_line]
            current_len = len(header_block) + added_len
        else:
            current_lines.append(row_line)
            current_len += added_len

    if len(current_lines) > 1:
        chunks.append("\n".join(current_lines))
    return chunks


def chunk_text(
    text: str,
    max_words: int = 380,
    overlap_words: int = 60,
) -> list[str]:
    """Split page prose into paragraph-aware overlapping chunks."""
    normalized = _MULTI_NL_RE.sub("\n\n", text.replace("\r\n", "\n")).strip()
    if not normalized:
        return []
    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    words_all = normalized.split()
    if len(words_all) <= max_words:
        return [normalized]

    chunks: list[str] = []
    current_paras: list[str] = []
    current_words = 0

    for para in paragraphs:
        p_words = para.split()
        # Handle a single very long paragraph by sliding-window splitting
        if len(p_words) > max_words:
            if current_paras:
                chunks.append("\n\n".join(current_paras))
                current_paras = []
                current_words = 0
            step = max(1, max_words - overlap_words)
            for start in range(0, len(p_words), step):
                window = p_words[start : start + max_words]
                if window:
                    chunks.append(" ".join(window))
                if start + max_words >= len(p_words):
                    break
            continue

        if current_paras and (current_words + len(p_words)) > max_words:
            chunks.append("\n\n".join(current_paras))
            # Seed next chunk with overlap words from tail of previous chunk
            prev_words = " ".join(current_paras).split()
            overlap = " ".join(prev_words[-overlap_words:]) if overlap_words > 0 else ""
            current_paras = [overlap, para] if overlap else [para]
            current_words = (len(overlap.split()) if overlap else 0) + len(p_words)
        else:
            current_paras.append(para)
            current_words += len(p_words)

    if current_paras:
        chunks.append("\n\n".join(current_paras))
    return chunks


def _approx_token_count(text: str) -> int:
    return max(1, int(round(len(text.split()) * 1.3)))


def _detect_section_heading(page: pymupdf.Page, previous_section: str) -> str:
    """Detect the dominant section heading near the top of a PDF page."""
    height = page.rect.height or 1.0
    top_limit = height * 0.22
    page_dict = page.get_text("dict")
    candidates: list[tuple[float, float, str]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        if bbox[1] > top_limit:
            continue
        max_size = 0.0
        parts: list[str] = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                size = float(span.get("size", 0.0))
                if size > max_size:
                    max_size = size
                parts.append(txt)
        line_text = _WS_RE.sub(" ", " ".join(parts)).strip()
        if not line_text or len(line_text) < 3 or len(line_text) > 120:
            continue
        if _SECTION_HINT_RE.match(line_text):
            return line_text
        if not _is_numeric_like(line_text):
            candidates.append((max_size, -bbox[1], line_text))

    if candidates:
        candidates.sort(reverse=True)
        best = candidates[0][2]
        if len(best.split()) <= 16:
            return best
    return previous_section


def _center_inside_any(
    block_bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
    pad: float = 2.0,
) -> bool:
    cx = (block_bbox[0] + block_bbox[2]) / 2.0
    cy = (block_bbox[1] + block_bbox[3]) / 2.0
    for x0, top, x1, bottom in table_bboxes:
        if (x0 - pad) <= cx <= (x1 + pad) and (top - pad) <= cy <= (bottom + pad):
            return True
    return False


def _extract_non_table_text(
    page: pymupdf.Page,
    table_bboxes: list[tuple[float, float, float, float]],
) -> str:
    blocks = page.get_text("blocks")
    kept: list[str] = []
    for block in blocks:
        # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        if table_bboxes and _center_inside_any(bbox, table_bboxes):
            continue
        txt = _clean_cell(block[4]) if "\n" not in block[4] else block[4].strip()
        if txt:
            kept.append(txt)
    return "\n\n".join(kept)


def _page_looks_numeric_dense(page_text: str) -> bool:
    tokens = page_text.split()
    if len(tokens) < 12:
        return False
    numeric_tokens = sum(1 for t in tokens if _is_numeric_like(t))
    return numeric_tokens >= 8 and (numeric_tokens / len(tokens)) >= 0.10


def _extract_page_tables(
    plumber_page: pdfplumber.page.Page,
    page_text: str,
) -> list[tuple[tuple[float, float, float, float], list[str], list[list[str]]]]:
    accepted: list[tuple[tuple[float, float, float, float], list[str], list[list[str]]]] = []
    raw_tables = plumber_page.find_tables()
    used_text_fallback = False

    if not raw_tables and _page_looks_numeric_dense(page_text):
        raw_tables = plumber_page.find_tables(table_settings=_TEXT_STRATEGY_TABLE_SETTINGS)
        used_text_fallback = True

    for tbl in raw_tables:
        try:
            raw_rows = tbl.extract()
        except Exception:
            continue
        if not raw_rows:
            continue
        headers, rows = normalize_table_grid(
            raw_rows,
            min_rows=3 if used_text_fallback else 2,
            min_cols=2,
            max_cols=15 if used_text_fallback else 20,
            require_numeric=used_text_fallback,
        )
        if not headers or not rows:
            continue
        # Reject single-row or overly sparse fallback false positives
        if used_text_fallback:
            num_count = sum(1 for r in rows for c in r if _is_numeric_like(c))
            if num_count < 3:
                continue
        bbox = tuple(float(v) for v in tbl.bbox)
        accepted.append((bbox, headers, rows))

    return accepted


def parse_pdf(doc: CorpusDocument, pdf_path: Path) -> ParsedDocument:
    """Parse a corporate financial PDF into structured chunks and page tables."""
    sha256 = compute_sha256(pdf_path)
    chunks: list[DocumentChunk] = []
    tables: list[ExtractedTable] = []
    previous_section = ""

    with pymupdf.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        page_count = len(fitz_doc)
        for page_idx in range(page_count):
            page_num = page_idx + 1
            fitz_page = fitz_doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]

            page_text = fitz_page.get_text("text") or ""
            section = _detect_section_heading(fitz_page, previous_section)
            previous_section = section

            page_tables = _extract_page_tables(plumber_page, page_text)
            table_bboxes = [bbox for bbox, _, _ in page_tables]

            chunk_index = 0
            for table_idx, (bbox, headers, rows) in enumerate(page_tables):
                full_md = format_table_markdown(headers, rows)
                table_sample = full_md[:1500]
                statement_type = infer_statement_type(section, page_text, table_sample)
                unit = infer_unit(page_text, table_sample)
                period = infer_period(page_text, headers, doc.fiscal_year)
                table_json = build_table_json(headers, rows, statement_type, unit, period)

                tables.append(
                    ExtractedTable(
                        doc_id=doc.doc_id,
                        company=doc.company,
                        fiscal_year=doc.fiscal_year,
                        page_num=page_num,
                        table_index=table_idx,
                        section=section,
                        statement_type=statement_type,
                        unit=unit,
                        period=period,
                        table_markdown=full_md,
                        table_json=table_json,
                    )
                )

                for part_idx, md_part in enumerate(split_table_markdown(headers, rows)):
                    prefix = (
                        f"[{doc.company} | {doc.fiscal_year} | p.{page_num}"
                        f" | {section or 'General'} | TABLE"
                        f" | type={statement_type} | unit={unit} | period={period}]"
                    )
                    content = f"{prefix}\n{md_part}"
                    chunks.append(
                        DocumentChunk(
                            doc_id=doc.doc_id,
                            company=doc.company,
                            fiscal_year=doc.fiscal_year,
                            page_num=page_num,
                            chunk_index=chunk_index,
                            section=section,
                            chunk_type="table",
                            content=content,
                            token_count=_approx_token_count(content),
                            metadata={
                                "doc_type": doc.doc_type,
                                "table_index": table_idx,
                                "table_part": part_idx,
                                "statement_type": statement_type,
                                "unit": unit,
                                "period": period,
                                "bbox": [round(v, 1) for v in bbox],
                            },
                        )
                    )
                    chunk_index += 1

            non_table_text = _extract_non_table_text(fitz_page, table_bboxes)
            for text_part in chunk_text(non_table_text):
                if len(text_part.strip()) < 25:
                    continue
                prefix = (
                    f"[{doc.company} | {doc.fiscal_year} | p.{page_num}"
                    f" | {section or 'General'} | TEXT]"
                )
                content = f"{prefix}\n{text_part}"
                chunks.append(
                    DocumentChunk(
                        doc_id=doc.doc_id,
                        company=doc.company,
                        fiscal_year=doc.fiscal_year,
                        page_num=page_num,
                        chunk_index=chunk_index,
                        section=section,
                        chunk_type="text",
                        content=content,
                        token_count=_approx_token_count(content),
                        metadata={"doc_type": doc.doc_type},
                    )
                )
                chunk_index += 1

    return ParsedDocument(
        doc_id=doc.doc_id,
        company=doc.company,
        fiscal_year=doc.fiscal_year,
        doc_type=doc.doc_type,
        source_filename=doc.filename,
        sha256=sha256,
        page_count=page_count,
        chunks=chunks,
        tables=tables,
    )
