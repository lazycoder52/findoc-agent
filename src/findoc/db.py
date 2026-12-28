"""PostgreSQL + pgvector connection helpers and idempotent schema initialization."""

from __future__ import annotations

import argparse
import json

import psycopg
from pgvector.psycopg import register_vector

from findoc.config import Settings, get_settings

REQUIRED_TABLES: tuple[str, ...] = ("chunks", "documents", "page_tables")


def get_connection(
    settings: Settings | None = None,
    *,
    register_vec: bool = True,
    autocommit: bool = False,
) -> psycopg.Connection:
    """Open a psycopg connection and optionally register the pgvector adapter."""
    cfg = settings or get_settings()
    conn = psycopg.connect(cfg.database_url, autocommit=autocommit)
    if register_vec:
        register_vector(conn)
    return conn


def build_schema_sql(embedding_dim: int = 384) -> str:
    """Return idempotent DDL for documents, chunks (pgvector HNSW), and page_tables.

    Note: Intentionally omits Postgres tsvector/ts_rank columns because lexical
    retrieval uses real BM25 (Operating Rule 7).
    """
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    doc_type TEXT NOT NULL DEFAULT 'annual_report',
    source_filename TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    page_count INTEGER NOT NULL CHECK (page_count > 0),
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    company TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    page_num INTEGER NOT NULL CHECK (page_num > 0),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    section TEXT NOT NULL DEFAULT '',
    chunk_type TEXT NOT NULL CHECK (chunk_type IN ('text', 'table')),
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0 CHECK (token_count >= 0),
    embedding vector({embedding_dim}),
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, page_num, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_company_fy ON chunks (company, fiscal_year);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks (doc_id, page_num);
CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks (chunk_type);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS page_tables (
    table_id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    company TEXT NOT NULL,
    fiscal_year TEXT NOT NULL,
    page_num INTEGER NOT NULL CHECK (page_num > 0),
    table_index INTEGER NOT NULL DEFAULT 0 CHECK (table_index >= 0),
    section TEXT NOT NULL DEFAULT '',
    statement_type TEXT NOT NULL DEFAULT 'unknown',
    unit TEXT NOT NULL DEFAULT 'unknown',
    period TEXT NOT NULL DEFAULT 'unknown',
    table_markdown TEXT NOT NULL,
    table_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, page_num, table_index)
);

CREATE INDEX IF NOT EXISTS idx_page_tables_doc_page ON page_tables (doc_id, page_num);
CREATE INDEX IF NOT EXISTS idx_page_tables_company_fy ON page_tables (company, fiscal_year);
"""


def init_db(settings: Settings | None = None) -> list[str]:
    """Create the pgvector extension and core schema tables idempotently."""
    cfg = settings or get_settings()
    ddl = build_schema_sql(embedding_dim=cfg.embedding_dim)
    with get_connection(cfg, register_vec=False, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name
                """
            )
            tables = [row[0] for row in cur.fetchall()]
        conn.commit()
    return tables


def check_db(settings: Settings | None = None) -> dict[str, object]:
    """Inspect Postgres version, pgvector extension version, and core table counts."""
    cfg = settings or get_settings()
    with get_connection(cfg, register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW server_version")
            pg_version = cur.fetchone()[0]

            cur.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            row = cur.fetchone()
            pgvector_version = row[0] if row else None

            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name
                """
            )
            existing_tables = [r[0] for r in cur.fetchall()]

            counts: dict[str, int] = {}
            for table in REQUIRED_TABLES:
                if table in existing_tables:
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                    counts[table] = int(cur.fetchone()[0])

    return {
        "status": "ok" if pgvector_version and all(
            t in existing_tables for t in REQUIRED_TABLES
        ) else "incomplete",
        "postgres_version": pg_version,
        "pgvector_version": pgvector_version,
        "tables": existing_tables,
        "counts": counts,
        "embedding_dim": cfg.embedding_dim,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FinDoc-Agent database utility.")
    parser.add_argument("--init", action="store_true", help="Initialize schema and pgvector.")
    parser.add_argument("--check", action="store_true", help="Verify database health and schema.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.init and not args.check:
        args.check = True

    if args.init:
        tables = init_db()
        if not args.check:
            print(json.dumps({"initialized": True, "tables": tables}, indent=2))
            return 0

    status = check_db()
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
