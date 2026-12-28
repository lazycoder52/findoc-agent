"""Step 2 tests: parser unit tests and live ingested PostgreSQL + pgvector checks."""

from __future__ import annotations

import numpy as np

from findoc.db import get_connection
from findoc.ingest.embedder import get_embedder
from findoc.ingest.parser import (
    build_table_json,
    chunk_text,
    format_table_markdown,
    infer_period,
    infer_statement_type,
    infer_unit,
    normalize_table_grid,
    split_table_markdown,
)


def test_infer_statement_type() -> None:
    assert (
        infer_statement_type("Consolidated Statement of Profit and Loss", "", "")
        == "income_statement"
    )
    assert infer_statement_type("", "Total equity and liabilities", "") == "balance_sheet"
    assert (
        infer_statement_type("", "", "Cash flows from operating activities 12,345")
        == "cash_flow"
    )
    assert infer_statement_type("Segment Information", "", "") == "segment"
    assert infer_statement_type("Asset Quality", "Gross NPA 1.33%", "") == "asset_quality"


def test_infer_unit() -> None:
    assert infer_unit("(₹ in crore)", "") == "INR_crore"
    assert infer_unit("", "Amounts in Rs. crores except share data") == "INR_crore"
    assert infer_unit("All figures in USD million", "") == "USD_million"
    assert infer_unit("Margin (%)", "") == "percent"
    assert infer_unit("No currency mentioned", "Text only") == "unknown"


def test_infer_period() -> None:
    assert infer_period("", ["Particulars", "FY25", "FY24"], "FY25") == "FY25_vs_FY24"
    assert infer_period("", ["Metric", "Q4 FY25", "Q4 FY24"], "FY25") == "Q4_FY25_vs_Q4_FY24"
    assert infer_period("Results for Q4 FY25", ["Metric", "Value"], "FY25") == "Q4_FY25"
    assert infer_period("Annual Filing", ["Metric", "Amount"], "FY25") == "FY25"


def test_normalize_format_and_table_json() -> None:
    raw = [
        ["Metric", "FY25", None, "FY25"],
        [None, None, None, None],
        ["Revenue | Net", "100,200", "", "90,100"],
        ["PAT", "12,300", "", "11,000"],
    ]
    headers, rows = normalize_table_grid(raw)
    assert headers == ["Metric", "FY25", "FY25_2"]
    assert len(rows) == 2

    md = format_table_markdown(headers, rows)
    assert "| Metric | FY25 | FY25_2 |" in md
    assert "Revenue \\| Net" in md

    tj = build_table_json(headers, rows, "income_statement", "INR_crore", "FY25_vs_FY24")
    assert tj["statement_type"] == "income_statement"
    assert tj["unit"] == "INR_crore"
    assert tj["n_rows"] == 2
    assert tj["n_cols"] == 3
    assert tj["rows"][0]["row_label"] == "Revenue | Net"
    assert tj["rows"][0]["cells"]["FY25"] == "100,200"


def test_split_table_markdown_repeats_headers() -> None:
    headers = ["Line Item", "FY25", "FY24"]
    rows = [[f"Financial Metric Row {i}", f"{1000 + i}", f"{900 + i}"] for i in range(40)]
    parts = split_table_markdown(headers, rows, max_chars=450)
    assert len(parts) > 1
    for part in parts:
        lines = part.splitlines()
        assert lines[0] == "| Line Item | FY25 | FY24 |"
        assert lines[1] == "| --- | --- | --- |"


def test_chunk_text_overlap_and_bounds() -> None:
    paras = [" ".join([f"word{i}_{j}" for j in range(120)]) for i in range(5)]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, max_words=260, overlap_words=40)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 310 for c in chunks)


def test_ingested_corpus_meets_scale_requirements() -> None:
    with get_connection(register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), COALESCE(SUM(page_count), 0) FROM documents")
            doc_count, total_pages = cur.fetchone()
            cur.execute(
                "SELECT chunk_type, COUNT(*) FROM chunks GROUP BY chunk_type"
            )
            chunk_counts = dict(cur.fetchall())
            cur.execute("SELECT COUNT(*) FROM page_tables")
            table_count = int(cur.fetchone()[0])

    assert doc_count >= 5
    assert total_pages >= 300
    assert chunk_counts.get("text", 0) > 0
    assert chunk_counts.get("table", 0) > 0
    assert table_count > 0


def test_chunk_embeddings_are_normalized_384d() -> None:
    with get_connection(register_vec=True, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT embedding FROM chunks WHERE embedding IS NOT NULL LIMIT 20")
            rows = cur.fetchall()

    assert len(rows) == 20
    for (vec,) in rows:
        arr = np.asarray(vec.to_list(), dtype=np.float32)
        assert arr.shape == (384,)
        norm = float(np.linalg.norm(arr))
        assert 0.99 <= norm <= 1.01


def test_page_tables_store_financial_provenance_and_json() -> None:
    with get_connection(register_vec=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*),
                       COUNT(*) FILTER (WHERE statement_type <> 'unknown'),
                       COUNT(*) FILTER (WHERE unit <> 'unknown')
                FROM page_tables
                """
            )
            total, typed, with_unit = cur.fetchone()
            cur.execute(
                """
                SELECT table_markdown, table_json
                FROM page_tables
                WHERE statement_type <> 'unknown'
                LIMIT 5
                """
            )
            samples = cur.fetchall()

    assert total > 0
    assert typed > 0
    assert with_unit > 0
    for md, tj in samples:
        assert "|" in md
        assert isinstance(tj, dict)
        assert "headers" in tj and "rows" in tj
        assert len(tj["rows"]) > 0


def test_live_vector_search_returns_relevant_company_chunk() -> None:
    embedder = get_embedder()
    q_vec = embedder.embed_query("Infosys consolidated revenue and operating profit FY25")
    with get_connection(register_vec=True, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT company, doc_id, page_num, (embedding <=> %s::vector) AS dist
                FROM chunks
                ORDER BY dist ASC
                LIMIT 5
                """,
                (q_vec,),
            )
            top5 = cur.fetchall()

    assert len(top5) == 5
    companies = [row[0] for row in top5]
    assert "Infosys" in companies
