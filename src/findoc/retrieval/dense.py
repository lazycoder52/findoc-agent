"""Dense vector retriever backed by PostgreSQL pgvector cosine distance."""

from __future__ import annotations

from findoc.config import Settings, get_settings
from findoc.db import get_connection
from findoc.ingest.embedder import LocalBGEEmbedder, get_embedder
from findoc.retrieval.models import RetrievalChunk, RetrievalFilter


class DenseRetriever:
    """Retrieves chunks from `chunks` using pgvector `<=>` cosine distance."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: LocalBGEEmbedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedder = embedder

    @property
    def embedder(self) -> LocalBGEEmbedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.settings)
        return self._embedder

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievalChunk]:
        """Run filtered cosine similarity search against pgvector."""
        if top_k <= 0:
            return []
        flt = filters or RetrievalFilter()
        q_vec = self.embedder.embed_query(query)

        clauses = ["embedding IS NOT NULL"]
        params: list[object] = [q_vec]

        if flt.company:
            clauses.append("LOWER(company) = LOWER(%s)")
            params.append(flt.company)
        if flt.fiscal_year:
            clauses.append("LOWER(fiscal_year) = LOWER(%s)")
            params.append(flt.fiscal_year)
        if flt.doc_id:
            clauses.append("doc_id = %s")
            params.append(flt.doc_id)
        if flt.chunk_type:
            clauses.append("chunk_type = %s")
            params.append(flt.chunk_type)

        where_sql = " AND ".join(clauses)
        params.extend([q_vec, top_k])

        sql = f"""
            SELECT
                chunk_id,
                doc_id,
                company,
                fiscal_year,
                page_num,
                chunk_index,
                section,
                chunk_type,
                content,
                metadata,
                1.0 - (embedding <=> %s::vector) AS cosine_similarity
            FROM chunks
            WHERE {where_sql}
            ORDER BY (embedding <=> %s::vector) ASC, chunk_id ASC
            LIMIT %s
        """

        with get_connection(self.settings, register_vec=True, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        results: list[RetrievalChunk] = []
        for rank, row in enumerate(rows, start=1):
            results.append(
                RetrievalChunk(
                    chunk_id=int(row[0]),
                    doc_id=row[1],
                    company=row[2],
                    fiscal_year=row[3],
                    page_num=int(row[4]),
                    chunk_index=int(row[5]),
                    section=row[6] or "",
                    chunk_type=row[7],
                    content=row[8],
                    score=float(row[10]),
                    rank=rank,
                    retriever="dense",
                    metadata=dict(row[9] or {}),
                )
            )
        return results
