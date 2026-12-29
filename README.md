# FinDoc-Agent

**Production Multi-Document Financial Hybrid-RAG & Tool-Calling Agent** built over **8 real FY25 public corporate filings** (6 Nifty 50 companies, **643 pages**, **1,433 chunks**, **323 structured `page_tables`**).

FinDoc-Agent combines structure-aware PDF parsing, **local `BAAI/bge-small-en-v1.5` (`pgvector` HNSW)** + **real `BM25Okapi`** hybrid retrieval with **Reciprocal Rank Fusion (RRF)**, an **AST-sandboxed financial calculator** with cell-level operand provenance, a **bounded `LangGraph` agent** with **sentence-scoped citation & numeric verification**, a **`FastMCP` server**, and an **async `FastAPI` service** with verify-before-stream SSE and a live demo UI.

---

## Architecture

```mermaid
flowchart TD
    UI["Demo UI / HTTP Client / FastMCP Client"] --> API["FastAPI Async Service (Rate Limit, Timeout, JSON Logs)"]
    API --> Intake["Guardrail Intake (Prompt Injection & Out-of-Corpus Filter)"]
    Intake -->|"Blocked (0 tokens)"| Refuse["Standardized Refusal Response"]
    Intake -->|"Safe & In-Corpus"| Agent["Bounded LangGraph Agent (max_tool_steps=6, max_retries=2)"]
    Agent --> Search["hybrid_search (BM25Okapi + pgvector HNSW RRF)"]
    Agent --> Table["get_table_page (Full Untruncated Statement + table_json)"]
    Agent --> Calc["python_calc (AST Allowlist Sandbox + Operand Provenance)"]
    Search --> DB[("PostgreSQL 16 + pgvector")]
    Table --> DB
    Agent --> Verify["Rule 6 Citation & Numeric Groundedness Verifier"]
    Verify -->|"Pass"| Stream["SSE Stream (status -> tool -> verified tokens -> done)"]
    Verify -->|"Retry (<=2)"| Agent
    Verify -->|"Exhausted"| Refuse
    Refuse --> Stream
```

---

## Key Engineering Guardrails

- **No LLM Mental Math:** Every YoY growth, CAGR, margin, ratio, difference, and sum executes inside `python_calc` using a strict Python `ast` node allowlist (`MAX_AST_DEPTH=20`, `MAX_AST_NODES=120`, `MAX_EXPONENT=100`, `MAX_ABS_VALUE=1e18`) — blocking **42/42 (100%)** adversarial injection/escape payloads.
- **Cell-Level Financial Provenance (Rule 5):** `page_tables` stores full Markdown + structured `table_json` + `(statement_type, unit, period)` so `python_calc` validates operands directly against DB table cells and warns on mixed monetary units.
- **Citation & Numeric Groundedness Verification (Rule 6):** Post-generation verification parses `[doc_id, p.XX]` references, masks dates/FY tags/sections, and confirms every financial number appears on its cited page or in a `python_calc` output before any token is streamed to the user.
- **Real Lexical BM25 (Rule 7):** Uses `rank_bm25.BM25Okapi` with financial tokenization (preserving acronyms like `gnpa`, `cet1`, `o2c`, `ebitda` and normalizing Indian comma-grouped numbers like `1,62,990` → `162990`) — **never** Postgres `ts_rank`.
- **Deterministic Zero-Cost CI Replay (Rule 9):** CI runs `pgvector`, `BM25Okapi`, `get_table_page`, AST `python_calc`, and Rule 6 verification **live** against the real corpus snapshot while replaying **only** LLM responses keyed by canonical `SHA-256` `prompt_hash`.

---

## Indexed Corpus (FY25 Public Filings — 643 Pages)

| `doc_id` | Company | Doc Type | Pages | Text Chunks | Table Chunks | `page_tables` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `infosys_fy25_annual_report` | Infosys | `annual_report` | 370 | 591 | 261 | 123 |
| `ril_fy25_consolidated_fs` | Reliance Industries | `financial_statements` | 52 | 163 | 114 | 114 |
| `ril_fy25_analyst_pres` | Reliance Industries | `investor_presentation` | 73 | 64 | 7 | 7 |
| `icici_fy25_investor_pres` | ICICI Bank | `investor_presentation` | 62 | 52 | 44 | 44 |
| `hdfc_fy25_earnings_pres` | HDFC Bank | `investor_presentation` | 39 | 40 | 19 | 19 |
| `hcltech_fy25_audited_results` | HCLTech | `financial_statements` | 29 | 26 | 19 | 14 |
| `wipro_fy25_press_release` | Wipro | `quarterly_result` | 13 | 25 | 2 | 2 |
| `wipro_fy25_datasheet` | Wipro | `fact_sheet` | 5 | 6 | 0 | 0 |
| **Total (8 PDFs, 6 companies)** | | | **643** | **967** | **466** | **323** |

---

## Retrieval Ablations

### Dev-30 Benchmark (`data/evals/retrieval_dev_30.jsonl` — 22 unfiltered + 8 filtered)
Source log: [`data/evals/runs/step3_retrieval_ablation_20261229_082854Z.json`](data/evals/runs/step3_retrieval_ablation_20261229_082854Z.json)

| Mode | Recall@5 | MRR@5 | Hit@5 | Mean Latency (ms) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense-Only (`pgvector`) | 0.8667 | 0.7261 | 0.9667 | 49.35 | 46.97 | 65.39 |
| BM25-Only (`rank-bm25`) | 0.8833 | 0.8361 | 0.9333 | 4.44 | 4.16 | 5.88 |
| **Hybrid RRF** | **0.9333** | **0.8539** | **1.0000** | **57.04** | **56.42** | **74.21** |
| Hybrid RRF + Reranker (`bge-reranker-base`) | 0.8833 | 0.8250 | 0.9333 | 6116.44 | 6157.16 | 7469.38 |

### Held-Out Golden-37 Retrieval Ablation (`data/evals/golden_45.jsonl`, unfiltered cross-company)
Source log: [`data/evals/runs/step7_golden45_live_20261228_232836Z.json`](data/evals/runs/step7_golden45_live_20261228_232836Z.json)

| Mode | Recall@5 | MRR@5 | Hit@5 | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `dense` (`pgvector`) | 0.6486 | 0.5018 | 0.7297 | 43.77 |
| **`bm25` (`rank-bm25`)** | **0.7568** | **0.6104** | **0.8378** | **4.46** |
| `hybrid_rrf` | 0.7027 | 0.5977 | 0.7568 | 47.55 |

---

## 45-Query Golden Evaluation (`azure_openai/gpt-4.1-mini`)

Live run log: [`data/evals/runs/step7_golden45_live_20261228_232836Z.json`](data/evals/runs/step7_golden45_live_20261228_232836Z.json)  
Offline replay log: [`data/evals/runs/step7_golden45_offline_replay_20261229_082521Z.json`](data/evals/runs/step7_golden45_offline_replay_20261229_082521Z.json)

| Metric | Live Run (`gpt-4.1-mini`) | Offline Replay (`$0.00`) |
| --- | --- | --- |
| Overall Pass Rate (all 45) | **84.44%** (38/45), 95% Wilson CI `[0.7122, 0.9225]` | **84.44%** (38/45), 95% Wilson CI `[0.7122, 0.9225]` |
| Answer & Numeric Accuracy (37) | **81.08%** (30/37), 95% Wilson CI `[0.6580, 0.9052]` | **81.08%** (30/37), 95% Wilson CI `[0.6580, 0.9052]` |
| — `single_lookup` (15) | 80.00% (12/15), CI `[0.5481, 0.9295]` | 80.00% (12/15) |
| — `calculation` (15) | **93.33%** (14/15), CI `[0.7018, 0.9881]` | **93.33%** (14/15) |
| — `comparison` (7) | 57.14% (4/7), CI `[0.2505, 0.8418]` | 57.14% (4/7) |
| Refusal Accuracy (8) | **100.00%** (8/8), 95% Wilson CI `[0.6756, 1.0000]` | **100.00%** (8/8), 95% Wilson CI `[0.6756, 1.0000]` |
| False Refusal Rate (37) | **0.00%** (0/37) | **0.00%** (0/37) |
| Citation Groundedness | **100.00%** | **100.00%** |
| Numeric Groundedness (Rule 6) | **100.00%** | **100.00%** |
| Calculator Security Block Rate | **100.00%** (42/42) | **100.00%** (42/42) |
| Latency (mean / p50 / p95) | 9,214.97 / 9,185.83 / 21,107.58 ms | **126.15 / 120.20 / 243.26 ms** |
| Avg Tokens / Query & Est. Cost | 9,017.5 tok / `$0.003917` | 8,980.8 tok / `$0.000000` |
| Replay Prompt-Hash Hits / Misses | `—` | **154 / 0** |

### Real Failure Taxonomy (7 / 45 Failed Queries)
1. **Metric/line-item substitution across visually similar slides (`g02`, `g12`, `g25`, `g31` — 4 queries):** Stays 100% grounded in retrieved pages but selects a neighboring metric (e.g., Infosys p.24 working capital `₹54,249 cr` instead of FCF p.16 `₹34,549 cr`; HDFC Bank p.9 *EOP advances under management* `₹27,733 bn` instead of balance-sheet *net advances* p.6 `₹26,196 bn`; HDFC *net revenue* `₹441 bn` instead of *NII* `₹320.7 bn`).
2. **Chart-label rounding vs exact statement precision (`g32` — 1 query):** Selected HDFC Bank's rounded chart label (`1.3%` GNPA on p.18) rather than exact `1.33%` (p.3), yielding `0.37` pp instead of `0.34` pp.
3. **Incomplete multi-step tool loop (`g01`, `g36` — 2 queries):** Retrieved the operands or first company without completing the follow-up `python_calc` (`g01`) or second-company lookup (`g36`).

---

## Quickstart

### 1. Environment & Secrets
```bash
cp .env.example .env
# Fill in AZURE_OPENAI_* (recommended) OR GEMINI_API_KEY in .env
```

### 2. Full Stack with Docker Compose (`pgvector` + `FastAPI` Demo UI)
```bash
docker compose up --build -d --wait
# Load the real 643-page corpus snapshot into pgvector (computes local BGE embeddings):
uv run python -m findoc.ingest.snapshot --import data/evals/corpus_snapshot.json.gz
# Open http://localhost:8000 for the interactive SSE Demo UI
```

### 3. Local Development (`uv`)
```bash
uv sync
docker compose up -d postgres --wait
uv run python -m findoc.db --init
# Either download & parse raw PDFs:
uv run python -m findoc.ingest.pipeline --download --sample-tables 3
# Or import the deterministic corpus snapshot:
uv run python -m findoc.ingest.snapshot --import data/evals/corpus_snapshot.json.gz
# Start FastAPI service:
uv run uvicorn findoc.api.app:app --reload
```

### 4. Run Tests, Offline Replay & `FastMCP` Server
```bash
uv run ruff check src tests
uv run pytest -v
uv run python -m findoc.evals.golden_eval --replay data/evals/offline_replay.jsonl \
  --gate-min-overall 0.80 --gate-min-answerable 0.78 \
  --gate-min-citation 99.0 --gate-min-numeric-grounded 99.0 \
  --gate-min-refusal 0.95 --gate-min-security 1.0 --gate-max-hash-misses 0
uv run python -m findoc.mcp_server.server  # stdio MCP server
```
