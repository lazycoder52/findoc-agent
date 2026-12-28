"""Step 1 smoke tests: settings, PostgreSQL + pgvector schema, and rollback roundtrip."""

from __future__ import annotations

import json

import findoc
from findoc.config import Settings, get_settings
from findoc.db import REQUIRED_TABLES, check_db, get_connection, init_db


def test_package_version() -> None:
    assert findoc.__version__ == "0.1.0"


def test_settings_defaults_and_database_url() -> None:
    settings = Settings()
    assert settings.embedding_dim == 384
    assert settings.embedding_provider == "local"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.llm_provider == "azure_openai"
    assert "5433" in settings.database_url
    assert "/findoc" in settings.database_url
    assert get_settings().postgres_db == settings.postgres_db


def test_pgvector_extension_and_schema_initialized() -> None:
    tables = init_db()
    for table in REQUIRED_TABLES:
        assert table in tables

    status = check_db()
    assert status["status"] == "ok"
    assert status["pgvector_version"] is not None
    assert status["embedding_dim"] == 384

    with get_connection(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'chunks'
                """
            )
            chunk_cols = {r[0] for r in cur.fetchall()}
            assert {"embedding", "chunk_type", "section", "page_num", "company", "fiscal_year"} <= (
                chunk_cols
            )
            assert "tsv" not in chunk_cols

            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'page_tables'
                """
            )
            table_cols = {r[0] for r in cur.fetchall()}
            assert {
                "statement_type",
                "unit",
                "period",
                "table_markdown",
                "table_json",
            } <= table_cols


def test_roundtrip_insert_and_cosine_query_rolls_back() -> None:
    init_db()
    before = check_db()
    unit_vec = [0.0] * 384
    unit_vec[0] = 1.0
    query_vec = [0.0] * 384
    query_vec[0] = 1.0

    with get_connection(register_vec=True, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    doc_id, company, fiscal_year, doc_type, source_filename, sha256, page_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    "smoke_test_doc",
                    "SmokeCorp",
                    "FY25",
                    "annual_report",
                    "smoke.pdf",
                    "0" * 64,
                    1,
                ),
            )
            cur.execute(
                """
                INSERT INTO chunks (
                    doc_id, company, fiscal_year, page_num, chunk_index,
                    section, chunk_type, content, token_count, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    "smoke_test_doc",
                    "SmokeCorp",
                    "FY25",
                    1,
                    0,
                    "Financial Highlights",
                    "text",
                    "Smoke test revenue row.",
                    4,
                    unit_vec,
                ),
            )
            cur.execute(
                """
                INSERT INTO page_tables (
                    doc_id, company, fiscal_year, page_num, table_index,
                    section, statement_type, unit, period, table_markdown, table_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    "smoke_test_doc",
                    "SmokeCorp",
                    "FY25",
                    1,
                    0,
                    "Income Statement",
                    "income_statement",
                    "INR_crore",
                    "FY25",
                    "| Metric | FY25 |\n| --- | --- |\n| Revenue | 100 |",
                    json.dumps({"rows": [{"metric": "Revenue", "FY25": "100"}]}),
                ),
            )

            cur.execute(
                """
                SELECT doc_id, (embedding <=> %s::vector) AS cosine_distance
                FROM chunks
                WHERE doc_id = %s
                ORDER BY cosine_distance ASC
                LIMIT 1
                """,
                (query_vec, "smoke_test_doc"),
            )
            doc_id, cosine_distance = cur.fetchone()
            assert doc_id == "smoke_test_doc"
            assert abs(float(cosine_distance)) < 1e-6

            cur.execute(
                """
                SELECT statement_type, unit, period, table_json
                FROM page_tables
                WHERE doc_id = %s AND page_num = 1
                """,
                ("smoke_test_doc",),
            )
            stmt_type, unit, period, table_json = cur.fetchone()
            assert stmt_type == "income_statement"
            assert unit == "INR_crore"
            assert period == "FY25"
            assert table_json["rows"][0]["metric"] == "Revenue"

        conn.rollback()

    after = check_db()
    assert after["counts"] == before["counts"]
