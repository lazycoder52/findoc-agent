"""FastMCP server exposing FinDoc-Agent retrieval, table lookup, and AST calculator tools."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from findoc.agent.tools import FinDocToolContext, list_indexed_documents
from findoc.retrieval import HybridRetriever

mcp = FastMCP("findoc-agent")
_shared_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _shared_retriever
    if _shared_retriever is None:
        _shared_retriever = HybridRetriever()
    return _shared_retriever


@mcp.tool()
def hybrid_search(
    query: str,
    company: str | None = None,
    fiscal_year: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Search indexed FY25 corporate financial PDFs using Hybrid BM25 + pgvector RRF."""
    ctx = FinDocToolContext(retriever=_get_retriever())
    return ctx.run_hybrid_search(
        query=query,
        company=company,
        fiscal_year=fiscal_year,
        top_k=top_k,
    )


@mcp.tool()
def get_table_page(doc_id: str, page_num: int) -> dict[str, Any]:
    """Load full untruncated financial table(s) and page text for a specific PDF page."""
    ctx = FinDocToolContext(retriever=_get_retriever())
    return ctx.run_get_table_page(doc_id=doc_id, page_num=page_num)


@mcp.tool()
def python_calc(expression: str) -> dict[str, Any]:
    """Safely evaluate financial math expressions inside the strict AST sandbox."""
    ctx = FinDocToolContext(retriever=_get_retriever())
    return ctx.run_python_calc(expression=expression)


@mcp.tool()
def list_documents() -> dict[str, Any]:
    """List indexed FY25 corporate financial documents with page, chunk, and table counts."""
    docs = list_indexed_documents()
    return {"documents": docs, "count": len(docs)}


if __name__ == "__main__":
    mcp.run()
