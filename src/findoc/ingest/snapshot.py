"""Deterministic gzipped corpus snapshot export/import for zero-flake CI (Rule 9)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from findoc.config import Settings, get_settings
from findoc.db import get_connection, init_db
from findoc.ingest.embedder import get_embedder

DEFAULT_SNAPSHOT_PATH = Path("data/evals/corpus_snapshot.json.gz")


def export_snapshot(
    output_path: Path = DEFAULT_SNAPSHOT_PATH,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Export documents, chunks (without embeddings), and page_tables to gzipped JSON."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, company, fiscal_year, doc_type, source_filename,
                       sha256, page_count, metadata
                FROM documents
                ORDER BY doc_id
                """
            )
            docs = [list(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT doc_id, company, fiscal_year, page_num, chunk_index,
                       section, chunk_type, content, token_count, metadata
                FROM chunks
                ORDER BY doc_id, page_num, chunk_index
                """
            )
            chunks = [list(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT doc_id, company, fiscal_year, page_num, table_index,
                       section, statement_type, unit, period, table_markdown, table_json
                FROM page_tables
                ORDER BY doc_id, page_num, table_index
                """
            )
            tables = [list(r) for r in cur.fetchall()]

    payload: dict[str, Any] = {
        "documents": docs,
        "chunks": chunks,
        "page_tables": tables,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9)
    output_path.write_bytes(compressed)
    return {
        "documents": len(docs),
        "chunks": len(chunks),
        "page_tables": len(tables),
        "bytes_gz": len(compressed),
    }


def import_snapshot(
    input_path: Path = DEFAULT_SNAPSHOT_PATH,
    settings: Settings | None = None,
    *,
    force: bool = False,
) -> dict[str, int]:
    """Import corpus snapshot and compute fresh local BGE embeddings into pgvector."""
    cfg = settings or get_settings()
    init_db(cfg)

    data = json.loads(gzip.decompress(input_path.read_bytes()).decode("utf-8"))
    docs = data["documents"]
    chunks = data["chunks"]
    tables = data["page_tables"]

    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id, sha256 FROM documents")
            existing = dict(cur.fetchall())

    expected_hashes = {d[0]: d[5] for d in docs}
    if not force and existing == expected_hashes and len(docs) > 0:
        return {"documents": len(docs), "chunks": 0, "page_tables": 0, "skipped": 1}

    embedder = get_embedder(cfg)
    texts = [c[7] for c in chunks]
    vectors = embedder.embed_documents(texts) if texts else []

    with get_connection(cfg, register_vec=True, autocommit=False) as conn:
        with conn.cursor() as cur:
            for d in docs:
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (d[0],))
            cur.executemany(
                """
                INSERT INTO documents (
                    doc_id, company, fiscal_year, doc_type, source_filename,
                    sha256, page_count, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                [(d[0], d[1], d[2], d[3], d[4], d[5], d[6], json.dumps(d[7])) for d in docs],
            )
            cur.executemany(
                """
                INSERT INTO chunks (
                    doc_id, company, fiscal_year, page_num, chunk_index,
                    section, chunk_type, content, token_count, embedding, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                [
                    (
                        c[0],
                        c[1],
                        c[2],
                        c[3],
                        c[4],
                        c[5],
                        c[6],
                        c[7],
                        c[8],
                        vec,
                        json.dumps(c[9]),
                    )
                    for c, vec in zip(chunks, vectors, strict=True)
                ],
            )
            cur.executemany(
                """
                INSERT INTO page_tables (
                    doc_id, company, fiscal_year, page_num, table_index,
                    section, statement_type, unit, period, table_markdown, table_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                [
                    (
                        t[0],
                        t[1],
                        t[2],
                        t[3],
                        t[4],
                        t[5],
                        t[6],
                        t[7],
                        t[8],
                        t[9],
                        json.dumps(t[10]),
                    )
                    for t in tables
                ],
            )
        conn.commit()

    return {
        "documents": len(docs),
        "chunks": len(chunks),
        "page_tables": len(tables),
        "skipped": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export/import FinDoc-Agent corpus snapshot.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export", type=Path, dest="export_path")
    group.add_argument("--import", type=Path, dest="import_path")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.export_path is not None:
        result = export_snapshot(args.export_path)
    else:
        result = import_snapshot(args.import_path, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
