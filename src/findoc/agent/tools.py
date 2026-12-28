"""Shared core financial tools for both LangGraph Agent and FastMCP server."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from findoc.agent.calculator import CalcError, CalcResult, OperandProvenance, python_calc
from findoc.config import Settings, get_settings
from findoc.db import get_connection
from findoc.retrieval import HybridRetriever, RetrievalChunk


class ToolCallRecord(BaseModel):
    """Structured audit trace entry for a single agent tool call."""

    step: int = Field(gt=0)
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = Field(ge=0.0)
    ok: bool = True
    summary: str = ""


def fetch_page_tables(
    doc_id: str,
    page_num: int,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Load full untruncated `page_tables` rows for `(doc_id, page_num)` from PostgreSQL."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    doc_id, company, fiscal_year, page_num, table_index,
                    section, statement_type, unit, period, table_markdown, table_json
                FROM page_tables
                WHERE doc_id = %s AND page_num = %s
                ORDER BY table_index ASC
                """,
                (doc_id, int(page_num)),
            )
            rows = cur.fetchall()

    return [
        {
            "doc_id": r[0],
            "company": r[1],
            "fiscal_year": r[2],
            "page_num": int(r[3]),
            "table_index": int(r[4]),
            "section": r[5] or "",
            "statement_type": r[6] or "unknown",
            "unit": r[7] or "unknown",
            "period": r[8] or "unknown",
            "table_markdown": r[9],
            "table_json": r[10] if isinstance(r[10], dict) else {},
        }
        for r in rows
    ]


def fetch_page_chunks(
    doc_id: str,
    page_num: int,
    settings: Settings | None = None,
) -> list[RetrievalChunk]:
    """Load all chunks for `(doc_id, page_num)` from PostgreSQL."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    chunk_id, doc_id, company, fiscal_year, page_num,
                    chunk_index, section, chunk_type, content, metadata
                FROM chunks
                WHERE doc_id = %s AND page_num = %s
                ORDER BY chunk_index ASC
                """,
                (doc_id, int(page_num)),
            )
            rows = cur.fetchall()

    return [
        RetrievalChunk(
            chunk_id=int(r[0]),
            doc_id=r[1],
            company=r[2],
            fiscal_year=r[3],
            page_num=int(r[4]),
            chunk_index=int(r[5]),
            section=r[6] or "",
            chunk_type=r[7],
            content=r[8],
            score=1.0,
            rank=idx,
            retriever="page_lookup",
            metadata=dict(r[9] or {}),
        )
        for idx, r in enumerate(rows, start=1)
    ]


def list_indexed_documents(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return indexed corpus inventory with page, chunk, and table counts."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.doc_id,
                    d.company,
                    d.fiscal_year,
                    d.doc_type,
                    d.page_count,
                    COUNT(c.chunk_id) AS chunks,
                    COUNT(c.chunk_id) FILTER (WHERE c.chunk_type = 'text') AS text_chunks,
                    COUNT(c.chunk_id) FILTER (WHERE c.chunk_type = 'table') AS table_chunks,
                    (SELECT COUNT(*) FROM page_tables pt WHERE pt.doc_id = d.doc_id) AS page_tables
                FROM documents d
                LEFT JOIN chunks c ON c.doc_id = d.doc_id
                GROUP BY d.doc_id
                ORDER BY d.company, d.doc_id
                """
            )
            rows = cur.fetchall()

    return [
        {
            "doc_id": r[0],
            "company": r[1],
            "fiscal_year": r[2],
            "doc_type": r[3],
            "page_count": int(r[4]),
            "chunks": int(r[5]),
            "text_chunks": int(r[6]),
            "table_chunks": int(r[7]),
            "page_tables": int(r[8]),
        }
        for r in rows
    ]


class FinDocToolContext:
    """Stateful per-query context tracking retrieved evidence, tables, and calc outputs."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.retrieved_chunks: list[RetrievalChunk] = []
        self._seen_chunk_ids: set[int] = set()
        self.page_tables: list[dict[str, Any]] = []
        self._hydrated_table_pages: set[tuple[str, int]] = set()
        self.calc_results: list[CalcResult] = []
        self.tool_trace: list[ToolCallRecord] = []

    def _add_chunks(self, chunks: list[RetrievalChunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id not in self._seen_chunk_ids:
                self._seen_chunk_ids.add(chunk.chunk_id)
                self.retrieved_chunks.append(chunk)

    def _hydrate_tables_for_page(self, doc_id: str, page_num: int) -> list[dict[str, Any]]:
        key = (doc_id, int(page_num))
        if key in self._hydrated_table_pages:
            return [t for t in self.page_tables if (t["doc_id"], t["page_num"]) == key]
        self._hydrated_table_pages.add(key)
        tables = fetch_page_tables(doc_id, page_num, self.settings)
        self.page_tables.extend(tables)
        return tables

    def _record(
        self,
        tool_name: str,
        args: dict[str, Any],
        start_time: float,
        *,
        ok: bool,
        summary: str,
    ) -> None:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.tool_trace.append(
            ToolCallRecord(
                step=len(self.tool_trace) + 1,
                tool_name=tool_name,
                args=args,
                latency_ms=round(elapsed_ms, 2),
                ok=ok,
                summary=summary,
            )
        )

    def run_hybrid_search(
        self,
        query: str,
        company: str | None = None,
        fiscal_year: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run Hybrid RRF retrieval (default winner from Step 3 ablation)."""
        t0 = time.perf_counter()
        bounded_k = max(1, min(int(top_k), 10))
        res = self.retriever.search(
            query,
            mode="hybrid_rrf",
            top_k=bounded_k,
            company=company or None,
            fiscal_year=fiscal_year or None,
        )
        self._add_chunks(res.results)
        for chunk in res.results:
            self._hydrate_tables_for_page(chunk.doc_id, chunk.page_num)

        formatted = [
            {
                "rank": c.rank,
                "doc_id": c.doc_id,
                "company": c.company,
                "fiscal_year": c.fiscal_year,
                "page_num": c.page_num,
                "section": c.section,
                "chunk_type": c.chunk_type,
                "score": round(c.score, 5),
                "content": c.content[:1800],
            }
            for c in res.results
        ]
        pages_summary = ", ".join(f"{c.doc_id}:p.{c.page_num}" for c in res.results[:5])
        self._record(
            "hybrid_search",
            {
                "query": query,
                "company": company,
                "fiscal_year": fiscal_year,
                "top_k": bounded_k,
            },
            t0,
            ok=True,
            summary=f"{len(formatted)} chunks ({pages_summary})",
        )
        # Omit volatile latency_ms from ToolMessage so Rule 9 prompt hashes stay deterministic
        return {
            "query": query,
            "mode": res.mode,
            "results": formatted,
        }

    def run_get_table_page(self, doc_id: str, page_num: int) -> dict[str, Any]:
        """Fetch full untruncated financial table(s) and page text for `(doc_id, page_num)`."""
        t0 = time.perf_counter()
        tables = self._hydrate_tables_for_page(doc_id, int(page_num))
        page_chunks = fetch_page_chunks(doc_id, int(page_num), self.settings)
        self._add_chunks(page_chunks)

        if not tables and not page_chunks:
            self._record(
                "get_table_page",
                {"doc_id": doc_id, "page_num": int(page_num)},
                t0,
                ok=False,
                summary=f"Not found: {doc_id} p.{page_num}",
            )
            return {
                "found": False,
                "doc_id": doc_id,
                "page_num": int(page_num),
                "error": "No tables or chunks found for this doc_id and page_num.",
            }

        self._record(
            "get_table_page",
            {"doc_id": doc_id, "page_num": int(page_num)},
            t0,
            ok=True,
            summary=(
                f"{len(tables)} table(s), {len(page_chunks)} chunk(s) from {doc_id} p.{page_num}"
            ),
        )
        return {
            "found": True,
            "doc_id": doc_id,
            "page_num": int(page_num),
            "tables": [
                {
                    "table_index": t["table_index"],
                    "section": t["section"],
                    "statement_type": t["statement_type"],
                    "unit": t["unit"],
                    "period": t["period"],
                    "table_markdown": t["table_markdown"],
                }
                for t in tables
            ],
            "page_text_chunks": [
                {"chunk_type": c.chunk_type, "content": c.content[:2000]}
                for c in page_chunks
                if c.chunk_type == "text"
            ][:3],
        }

    def run_python_calc(
        self,
        expression: str,
        operands: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Execute deterministic math in the AST sandbox with optional Rule 5 provenance."""
        t0 = time.perf_counter()
        parsed_ops: list[OperandProvenance] = []
        if operands:
            for item in operands:
                try:
                    op = OperandProvenance.model_validate(item)
                    parsed_ops.append(op)
                    self._hydrate_tables_for_page(op.doc_id, op.page_num)
                except Exception as exc:
                    self._record(
                        "python_calc",
                        {"expression": expression, "operands_count": len(operands)},
                        t0,
                        ok=False,
                        summary=f"Invalid operand schema: {exc}",
                    )
                    return {"ok": False, "error": f"Invalid operand metadata: {exc}"}

        try:
            res = python_calc(
                expression,
                operands=parsed_ops or None,
                page_tables=self.page_tables if parsed_ops else None,
                require_provenance=False,
            )
        except CalcError as exc:
            self._record(
                "python_calc",
                {"expression": expression},
                t0,
                ok=False,
                summary=f"{type(exc).__name__}: {exc}",
            )
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

        self.calc_results.append(res)
        self._record(
            "python_calc",
            {"expression": expression, "operands_count": len(parsed_ops)},
            t0,
            ok=True,
            summary=(
                f"{expression} = {res.formatted} "
                f"(provenance_verified={res.provenance_verified})"
            ),
        )
        return {
            "ok": True,
            "expression": res.expression,
            "value": res.value,
            "rounded_value": res.rounded_value,
            "formatted": res.formatted,
            "provenance_verified": res.provenance_verified,
            "unit_warnings": res.unit_warnings,
        }


def build_langchain_tools(ctx: FinDocToolContext) -> list[BaseTool]:
    """Bind the 3 FinDoc tools to a per-query `FinDocToolContext`."""

    @tool
    def hybrid_search(
        query: str,
        company: str | None = None,
        fiscal_year: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search indexed FY25 corporate financial PDFs using Hybrid BM25 + pgvector RRF.

        Optional metadata filters: `company` (Infosys, Wipro, HCLTech, Reliance Industries,
        HDFC Bank, ICICI Bank) and `fiscal_year` (e.g. FY25).
        """
        return ctx.run_hybrid_search(
            query=query,
            company=company,
            fiscal_year=fiscal_year,
            top_k=top_k,
        )

    @tool
    def get_table_page(doc_id: str, page_num: int) -> dict[str, Any]:
        """Load the full untruncated financial table(s) and page text for a specific PDF page.

        Always use this before quoting exact statement figures or running `python_calc`.
        """
        return ctx.run_get_table_page(doc_id=doc_id, page_num=page_num)

    @tool
    def python_calc(
        expression: str,
        operands: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate financial math safely in an AST sandbox (NO mental math allowed).

        Supported helpers: `yoy_growth(current, previous)`, `cagr(start, end, periods)`,
        `margin(numerator, denominator)`, `ratio(numerator, denominator)`, `abs`, `round`,
        `min`, `max`, `sum`, and arithmetic (`+ - * / // % **`).
        Pass `operands` (list of dicts with `value`, `doc_id`, `page_num`, `row_label`,
        `column`, `statement_type`, `unit`, `period`) for cell-level provenance tracing.
        """
        return ctx.run_python_calc(expression=expression, operands=operands)

    return [hybrid_search, get_table_page, python_calc]
