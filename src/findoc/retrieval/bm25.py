"""Real lexical BM25 retriever using `rank_bm25.BM25Okapi` (no Postgres ts_rank)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from findoc.config import Settings, get_settings
from findoc.db import get_connection
from findoc.retrieval.models import RetrievalChunk, RetrievalFilter

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*", re.IGNORECASE)
_COMMA_NUMBER_RE = re.compile(r"^\d{1,3}(?:,\d{2,3})+(?:\.\d+)?$")


def tokenize_financial(text: str) -> list[str]:
    """Tokenize financial text while preserving acronyms and normalized numbers.

    Examples:
        - "1,62,990 crore" -> ["162990", "crore"]
        - "Q4 FY25 GNPA 1.33% O2C CET-1" -> ["q4", "fy25", "gnpa", "1.33", "o2c", "cet", "1"]
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".,")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        if _COMMA_NUMBER_RE.match(cleaned):
            tokens.append(cleaned.replace(",", ""))
        else:
            # Handle trailing/embedded comma splits cleanly while keeping decimals
            for part in cleaned.split(","):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


@dataclass(slots=True)
class _IndexedChunk:
    chunk_id: int
    doc_id: str
    company: str
    fiscal_year: str
    page_num: int
    chunk_index: int
    section: str
    chunk_type: str
    content: str
    metadata: dict[str, Any]


class BM25Retriever:
    """In-memory BM25Okapi index loaded directly from PostgreSQL `chunks`."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._items: list[_IndexedChunk] = []
        self._bm25: BM25Okapi | None = None

    def refresh(self) -> int:
        """Reload all chunks from PostgreSQL and rebuild the BM25Okapi index."""
        with get_connection(self.settings, register_vec=False, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        chunk_id, doc_id, company, fiscal_year, page_num,
                        chunk_index, section, chunk_type, content, metadata
                    FROM chunks
                    ORDER BY chunk_id ASC
                    """
                )
                rows = cur.fetchall()

        self._items = [
            _IndexedChunk(
                chunk_id=int(r[0]),
                doc_id=r[1],
                company=r[2],
                fiscal_year=r[3],
                page_num=int(r[4]),
                chunk_index=int(r[5]),
                section=r[6] or "",
                chunk_type=r[7],
                content=r[8],
                metadata=dict(r[9] or {}),
            )
            for r in rows
        ]
        if self._items:
            corpus_tokens = [tokenize_financial(item.content) for item in self._items]
            self._bm25 = BM25Okapi(corpus_tokens)
        else:
            self._bm25 = None
        return len(self._items)

    def _ensure_index(self) -> None:
        if self._bm25 is None and not self._items:
            self.refresh()

    @staticmethod
    def _matches(item: _IndexedChunk, flt: RetrievalFilter) -> bool:
        if flt.company and item.company.lower() != flt.company.lower():
            return False
        if flt.fiscal_year and item.fiscal_year.lower() != flt.fiscal_year.lower():
            return False
        if flt.doc_id and item.doc_id != flt.doc_id:
            return False
        if flt.chunk_type and item.chunk_type != flt.chunk_type:
            return False
        return True

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievalChunk]:
        """Score corpus chunks with BM25Okapi and return top-k matching filters."""
        if top_k <= 0:
            return []
        self._ensure_index()
        if self._bm25 is None or not self._items:
            return []

        flt = filters or RetrievalFilter()
        q_tokens = tokenize_financial(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        eligible: list[tuple[float, int, _IndexedChunk]] = []
        for idx, item in enumerate(self._items):
            if not self._matches(item, flt):
                continue
            eligible.append((float(scores[idx]), item.chunk_id, item))

        # Prefer strictly positive BM25 scores; sort deterministically by score desc, chunk_id asc
        positive = [entry for entry in eligible if entry[0] > 0.0]
        ranked_pool = positive if len(positive) >= top_k else eligible
        ranked_pool.sort(key=lambda entry: (-entry[0], entry[1]))
        top_entries = ranked_pool[:top_k]

        results: list[RetrievalChunk] = []
        for rank, (score, _, item) in enumerate(top_entries, start=1):
            results.append(
                RetrievalChunk(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    company=item.company,
                    fiscal_year=item.fiscal_year,
                    page_num=item.page_num,
                    chunk_index=item.chunk_index,
                    section=item.section,
                    chunk_type=item.chunk_type,  # type: ignore[arg-type]
                    content=item.content,
                    score=score,
                    rank=rank,
                    retriever="bm25",
                    metadata=dict(item.metadata),
                )
            )
        return results
