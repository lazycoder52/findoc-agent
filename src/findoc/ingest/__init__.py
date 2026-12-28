"""Structure-aware PDF ingestion, table extraction, and embedding indexing."""

from findoc.ingest.corpus import DEFAULT_CORPUS, download_corpus
from findoc.ingest.embedder import LocalBGEEmbedder, get_embedder
from findoc.ingest.models import (
    CorpusDocument,
    DocumentChunk,
    ExtractedTable,
    IngestionStats,
    ParsedDocument,
)
from findoc.ingest.parser import parse_pdf
from findoc.ingest.pipeline import fetch_sample_tables, ingest_document, run_ingestion

__all__ = [
    "CorpusDocument",
    "DEFAULT_CORPUS",
    "DocumentChunk",
    "ExtractedTable",
    "IngestionStats",
    "LocalBGEEmbedder",
    "ParsedDocument",
    "download_corpus",
    "fetch_sample_tables",
    "get_embedder",
    "ingest_document",
    "parse_pdf",
    "run_ingestion",
]
