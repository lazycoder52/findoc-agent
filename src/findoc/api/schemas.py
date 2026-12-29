"""Strict Pydantic v2 request and response contracts for the FinDoc-Agent FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from findoc.agent.tools import ToolCallRecord
from findoc.agent.verifier import CitationRef

IndexedCompany = Literal[
    "Infosys",
    "Wipro",
    "HCLTech",
    "Reliance Industries",
    "HDFC Bank",
    "ICICI Bank",
]


class QueryRequest(BaseModel):
    """Input payload for `/query` and `/query/stream`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=1500)
    company: IndexedCompany | None = None
    fiscal_year: Literal["FY25"] | None = None


class VerificationSummary(BaseModel):
    """Compact citation and numeric grounding summary returned by the API."""

    passed: bool
    is_refusal: bool
    citation_grounded_ratio: float
    numeric_grounded_ratio: float
    ungrounded_numbers: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)


class CalcTraceSummary(BaseModel):
    """Summary of a single deterministic `python_calc` execution."""

    expression: str
    formatted: str
    value: float
    provenance_verified: bool = False
    unit_warnings: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Verified JSON response returned by `POST /query` and SSE `done` event."""

    request_id: str
    query: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    citations: list[CitationRef] = Field(default_factory=list)
    verification: VerificationSummary
    tool_trace: list[ToolCallRecord] = Field(default_factory=list)
    calc_results: list[CalcTraceSummary] = Field(default_factory=list)
    retries_used: int = 0
    latency_ms: float = Field(ge=0.0)
    token_usage: dict[str, int] = Field(default_factory=dict)
    llm_provider: str = ""
    llm_model: str = ""


class DocumentSummary(BaseModel):
    """Indexed document statistics."""

    doc_id: str
    company: str
    fiscal_year: str
    doc_type: str
    page_count: int
    chunks: int
    text_chunks: int
    table_chunks: int
    page_tables: int


class DocumentsResponse(BaseModel):
    """Corpus inventory returned by `GET /documents`."""

    documents_total: int
    total_pages: int
    total_chunks: int
    total_page_tables: int
    companies: list[str]
    documents: list[DocumentSummary]


class PageDetailResponse(BaseModel):
    """Source page tables and text chunks returned by `GET /documents/{doc_id}/pages/{page}`."""

    doc_id: str
    page_num: int
    tables: list[dict[str, Any]] = Field(default_factory=list)
    chunks: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service and PostgreSQL + pgvector health contract."""

    status: Literal["ok", "degraded"]
    postgres_version: str | None = None
    pgvector_version: str | None = None
    documents_indexed: int = 0
    chunks_indexed: int = 0
    page_tables_indexed: int = 0
    llm_provider: str
    embedding_model: str
