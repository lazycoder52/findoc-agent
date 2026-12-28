"""Atomic ingestion pipeline indexing PDF chunks and structured tables into pgvector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from findoc.config import Settings, get_settings
from findoc.db import get_connection, init_db
from findoc.ingest.corpus import DEFAULT_CORPUS, DEFAULT_RAW_DIR, compute_sha256, download_corpus
from findoc.ingest.embedder import LocalBGEEmbedder, get_embedder
from findoc.ingest.models import IngestionStats, ParsedDocument
from findoc.ingest.parser import parse_pdf


def ingest_document(
    parsed: ParsedDocument,
    embedder: LocalBGEEmbedder,
    settings: Settings | None = None,
    *,
    force: bool = False,
) -> bool:
    """Insert a parsed document, its embedded chunks, and page_tables atomically.

    Returns True if ingested, False if skipped because an identical sha256 is already stored.
    """
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=True, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT sha256 FROM documents WHERE doc_id = %s",
                (parsed.doc_id,),
            )
            existing = cur.fetchone()
            if existing and existing[0] == parsed.sha256 and not force:
                conn.rollback()
                return False

        # Compute embeddings outside the write phase
        texts = [c.content for c in parsed.chunks]
        vectors = embedder.embed_documents(texts) if texts else []

        with conn.cursor() as cur:
            if existing:
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (parsed.doc_id,))

            cur.execute(
                """
                INSERT INTO documents (
                    doc_id, company, fiscal_year, doc_type, source_filename,
                    sha256, page_count, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    parsed.doc_id,
                    parsed.company,
                    parsed.fiscal_year,
                    parsed.doc_type,
                    parsed.source_filename,
                    parsed.sha256,
                    parsed.page_count,
                    json.dumps(
                        {
                            "text_chunks": sum(1 for c in parsed.chunks if c.chunk_type == "text"),
                            "table_chunks": sum(
                                1 for c in parsed.chunks if c.chunk_type == "table"
                            ),
                            "page_tables": len(parsed.tables),
                        }
                    ),
                ),
            )

            if parsed.chunks:
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        doc_id, company, fiscal_year, page_num, chunk_index,
                        section, chunk_type, content, token_count, embedding, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    [
                        (
                            c.doc_id,
                            c.company,
                            c.fiscal_year,
                            c.page_num,
                            c.chunk_index,
                            c.section,
                            c.chunk_type,
                            c.content,
                            c.token_count,
                            vec,
                            json.dumps(c.metadata),
                        )
                        for c, vec in zip(parsed.chunks, vectors, strict=True)
                    ],
                )

            if parsed.tables:
                cur.executemany(
                    """
                    INSERT INTO page_tables (
                        doc_id, company, fiscal_year, page_num, table_index,
                        section, statement_type, unit, period, table_markdown, table_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    [
                        (
                            t.doc_id,
                            t.company,
                            t.fiscal_year,
                            t.page_num,
                            t.table_index,
                            t.section,
                            t.statement_type,
                            t.unit,
                            t.period,
                            t.table_markdown,
                            json.dumps(t.table_json),
                        )
                        for t in parsed.tables
                    ],
                )

        conn.commit()
    return True


def _get_db_ingestion_stats(settings: Settings) -> IngestionStats:
    with get_connection(settings, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.doc_id,
                    d.company,
                    d.fiscal_year,
                    d.doc_type,
                    d.page_count,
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

    per_doc = [
        {
            "doc_id": r[0],
            "company": r[1],
            "fiscal_year": r[2],
            "doc_type": r[3],
            "page_count": int(r[4]),
            "text_chunks": int(r[5]),
            "table_chunks": int(r[6]),
            "page_tables": int(r[7]),
        }
        for r in rows
    ]
    return IngestionStats(
        documents_total=len(per_doc),
        total_pages=sum(d["page_count"] for d in per_doc),
        text_chunks=sum(d["text_chunks"] for d in per_doc),
        table_chunks=sum(d["table_chunks"] for d in per_doc),
        page_tables=sum(d["page_tables"] for d in per_doc),
        per_document=per_doc,
    )


def run_ingestion(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    download: bool = False,
    force: bool = False,
    settings: Settings | None = None,
) -> IngestionStats:
    """Ensure schema exists, optionally download PDFs, parse, embed, and index."""
    cfg = settings or get_settings()
    init_db(cfg)

    if download:
        items = download_corpus(raw_dir=raw_dir, corpus=DEFAULT_CORPUS, force=False)
    else:
        items = [
            (doc, raw_dir / doc.filename)
            for doc in DEFAULT_CORPUS
            if (raw_dir / doc.filename).is_file()
        ]

    if not items:
        raise FileNotFoundError(f"No corpus PDFs found in {raw_dir}. Pass --download to fetch.")

    embedder: LocalBGEEmbedder | None = None
    ingested = 0
    skipped = 0

    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id, sha256 FROM documents")
            stored_hashes = dict(cur.fetchall())

    for doc, pdf_path in items:
        if not force and stored_hashes.get(doc.doc_id) == compute_sha256(pdf_path):
            skipped += 1
            continue
        if embedder is None:
            embedder = get_embedder(cfg)
        print(f"Parsing {doc.doc_id} ({pdf_path.name})...", file=sys.stderr, flush=True)
        parsed = parse_pdf(doc, pdf_path)
        print(
            f"  -> {parsed.page_count} pages, {len(parsed.chunks)} chunks, "
            f"{len(parsed.tables)} tables; embedding & indexing...",
            file=sys.stderr,
            flush=True,
        )
        was_ingested = ingest_document(parsed, embedder, cfg, force=force)
        if was_ingested:
            ingested += 1
        else:
            skipped += 1

    stats = _get_db_ingestion_stats(cfg)
    stats.documents_ingested = ingested
    stats.documents_skipped = skipped
    return stats


def fetch_sample_tables(
    limit: int = 3,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Fetch up to `limit` rich financial tables from distinct companies for inspection."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    doc_id, company, fiscal_year, page_num, section,
                    statement_type, unit, period, table_markdown,
                    COALESCE((table_json->>'n_rows')::int, 0) AS n_rows
                FROM page_tables
                WHERE statement_type IN (
                    'income_statement', 'balance_sheet', 'cash_flow', 'segment'
                )
                  AND unit <> 'unknown'
                  AND COALESCE((table_json->>'n_rows')::int, 0) >= 5
                ORDER BY
                    CASE statement_type
                        WHEN 'income_statement' THEN 1
                        WHEN 'balance_sheet' THEN 2
                        WHEN 'cash_flow' THEN 3
                        ELSE 4
                    END,
                    LEAST(COALESCE((table_json->>'n_rows')::int, 0), 25) DESC,
                    doc_id, page_num
                LIMIT 100
                """
            )
            rows = cur.fetchall()

    selected: list[dict[str, Any]] = []
    seen_companies: set[str] = set()
    for r in rows:
        company = r[1]
        if company in seen_companies:
            continue
        seen_companies.add(company)
        selected.append(
            {
                "doc_id": r[0],
                "company": company,
                "fiscal_year": r[2],
                "page_num": int(r[3]),
                "section": r[4],
                "statement_type": r[5],
                "unit": r[6],
                "period": r[7],
                "n_rows": int(r[9]),
                "table_markdown": r[8],
            }
        )
        if len(selected) >= limit:
            break
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FinDoc-Agent PDF ingestion pipeline.")
    parser.add_argument("--download", action="store_true", help="Download missing corpus PDFs.")
    parser.add_argument("--force", action="store_true", help="Re-parse and re-index all PDFs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--sample-tables",
        type=int,
        default=0,
        help="Print N sample extracted financial tables after ingestion.",
    )
    args = parser.parse_args()

    stats = run_ingestion(raw_dir=args.raw_dir, download=args.download, force=args.force)
    output: dict[str, Any] = {"stats": stats.model_dump()}
    if args.sample_tables > 0:
        output["sample_tables"] = fetch_sample_tables(limit=args.sample_tables)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
