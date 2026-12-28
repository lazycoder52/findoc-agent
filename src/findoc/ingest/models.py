"""Pydantic v2 data models for structure-aware financial PDF ingestion."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CorpusDocument(BaseModel):
    """Metadata describing a public corporate financial PDF in the corpus."""

    doc_id: str
    company: str
    fiscal_year: str
    doc_type: str
    filename: str
    url: str


class ExtractedTable(BaseModel):
    """A full untruncated financial table extracted from a PDF page."""

    doc_id: str
    company: str
    fiscal_year: str
    page_num: int = Field(gt=0)
    table_index: int = Field(ge=0)
    section: str = ""
    statement_type: str = "unknown"
    unit: str = "unknown"
    period: str = "unknown"
    table_markdown: str
    table_json: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A retrieval chunk (text or Markdown table) bound to a PDF page."""

    doc_id: str
    company: str
    fiscal_year: str
    page_num: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    section: str = ""
    chunk_type: Literal["text", "table"]
    content: str
    token_count: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Full parsed representation of a single corporate PDF ready for indexing."""

    doc_id: str
    company: str
    fiscal_year: str
    doc_type: str
    source_filename: str
    sha256: str
    page_count: int = Field(gt=0)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)


class IngestionStats(BaseModel):
    """Summary metrics produced by an ingestion pipeline run."""

    documents_total: int = 0
    documents_ingested: int = 0
    documents_skipped: int = 0
    total_pages: int = 0
    text_chunks: int = 0
    table_chunks: int = 0
    page_tables: int = 0
    per_document: list[dict[str, Any]] = Field(default_factory=list)
