# FinDoc-Agent Study Guide (Module Walkthrough & 12 Interview Q&As)

A plain-English reference to every module in `FinDoc-Agent`, the engineering trade-offs made, and 12 tough interview questions grounded directly in this codebase and its real measured evaluation logs.

---

## Part 1: Plain-English Module Walkthrough

| Module | What It Does | Why It's Designed This Way |
| --- | --- | --- |
| `src/findoc/config.py` | Typed Pydantic v2 `Settings` loaded from `.env` (`llm_provider`, `embedding_model`, Postgres port `5433`, rate limit, timeout). | Switching between Azure OpenAI (`gpt-4.1-mini`), Gemini (`gemini-2.5-flash`), OpenAI, or Groq is a 1-line `.env` change. |
| `src/findoc/db.py` | Creates `documents`, `chunks` (`vector(384)` + HNSW cosine index), and `page_tables` (full Markdown + structured `table_json` + `statement_type`, `unit`, `period`). | HNSW needs no training step and supports incremental inserts; `page_tables` preserves untruncated financial statements for cell-level provenance. Intentionally omits `tsvector`/`ts_rank`. |
| `src/findoc/ingest/corpus.py` | Defines 8 real FY25 public corporate PDFs (6 Nifty 50 companies, 643 pages), downloads atomically with `%PDF-` magic-byte checks and SHA-256 hashing. | Atomic `.part` → rename avoids half-downloaded PDFs; SHA-256 makes re-ingestion idempotent. |
| `src/findoc/ingest/parser.py` | Dual-library parsing: `pdfplumber` extracts ruled tables (with strict numeric-dense text fallback), `PyMuPDF` extracts prose while skipping text blocks whose center lies inside any table `bbox`. | Prevents duplicate/garbled table numbers from polluting text embeddings. Oversized tables split across chunks with header rows **repeated** on every chunk. |
| `src/findoc/ingest/embedder.py` | Wraps local `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized) and applies BGE's retrieval query instruction prefix at query time only. | Zero indexing cost, full privacy (filings stay local during indexing), and CI can run real vector retrieval without external embedding API keys. |
| `src/findoc/ingest/snapshot.py` | Exports/imports a `1.0 MB` gzipped JSON snapshot of all extracted documents/chunks/tables and re-computes fresh local BGE embeddings on import. | Lets GitHub Actions CI run live `pgvector` + `BM25` tests deterministically without flaky external corporate-IR downloads. |
| `src/findoc/retrieval/dense.py` | Filtered `pgvector` `<=>` cosine distance search (`LOWER(company)`, `fiscal_year`, `doc_id`, `chunk_type`). | Captures semantic paraphrases (e.g., "shareholder payout strategy" → "Capital Allocation Policy"). |
| `src/findoc/retrieval/bm25.py` | Real `rank_bm25.BM25Okapi` index with `tokenize_financial()` preserving acronyms (`gnpa`, `cet1`, `o2c`) and normalizing Indian comma numbers (`1,62,990` → `162990`). | Outperforms `pgvector` on exact tickers, metrics, and financial statement headers (`0.7568` vs `0.6486` Recall@5 on Golden-37). |
| `src/findoc/retrieval/rrf.py` | Reciprocal Rank Fusion (`Σ 1 / (60 + rank)`). | Avoids fragile score normalization between bounded cosine similarity (`0..1`) and unbounded BM25 scores. |
| `src/findoc/retrieval/reranker.py` | Optional local cross-encoder (`BAAI/bge-reranker-base`). | Kept optional after Step 3 ablation proved it cost `5.69 s/query` on CPU and slightly hurt two Markdown-table queries. |
| `src/findoc/agent/calculator.py` | AST-sandboxed deterministic calculator (`yoy_growth`, `cagr`, `margin`, `ratio`, `sum`, `min`, `max`, `abs`, `round`) + Rule 5 `OperandProvenance` validation. | Strict AST allowlist + pre-eval bounds (`MAX_EXPONENT=100`, `MAX_AST_DEPTH=20`, `MAX_ABS_VALUE=1e18`) blocked **42/42 (100%)** adversarial payloads. |
| `src/findoc/agent/verifier.py` | Parses `[doc_id, p.XX]`, masks dates/FYs/sections, verifies every remaining number against its cited page or `python_calc`, and detects prompt injections & out-of-corpus entities. | Enforces **100.00%** citation and numeric groundedness on all 45 golden queries, blocking injections/OOC pre-LLM at **0 tokens / ~20 ms**. |
| `src/findoc/agent/llm.py` | Multi-provider LangChain factory (auto-handling Azure AI Foundry `/openai/v1` + classic Azure endpoints) + `compute_prompt_hash()` + `ScriptedReplayChatModel`. | Powers deterministic `SHA-256` prompt-hash replay (`154/0` hits/misses after pre-LLM future-year refusal) at `$0.00` API cost in CI. |
| `src/findoc/agent/tools.py` | Shared `FinDocToolContext` backing `hybrid_search`, `get_table_page`, and `python_calc` (omits volatile `latency_ms` from `ToolMessage` for deterministic hashing). | Single source of truth shared between `LangGraph` agent and `FastMCP` server. |
| `src/findoc/agent/graph.py` | Bounded `LangGraph` `StateGraph` (`guardrail_intake → agent ↔ tools → verify → END / retry / refuse`), `max_tool_steps=6`, `max_retries=2`. | Prevents runaway loops, auto-corrects bad citations, and refuses cleanly without echoing ungrounded numbers. |
| `src/findoc/mcp_server/server.py` | `FastMCP("findoc-agent")` stdio server exposing all 4 tools. | Makes FinDoc-Agent reusable by any MCP-compatible IDE/agent client with zero duplicated code. |
| `src/findoc/api/` | Async `FastAPI` service (`POST /query`, `POST /query/stream` SSE, `GET /documents`, `GET /documents/{doc_id}/pages/{page}`, `GET /health`), per-IP rate limiter, timeouts, structured JSON logs, and demo UI. | Offloads blocking DB/BM25/ML/LangGraph work via `asyncio.to_thread` + `wait_for`, and streams verified tokens **only after** Rule 6 passes. |
| `src/findoc/evals/` | `retrieval_ablation.py` (4-way dev ablation) and `golden_eval.py` (45-query golden eval, 95% Wilson CI, failure taxonomy, replay mode, CI metric threshold gates). | Links every single reported number directly to its timestamped JSON run log. |

---

## Part 2: 12 Tough Interview Questions & Answers

**1. Why didn't you use Postgres `tsvector`/`ts_rank` for keyword search instead of `rank-bm25`?**  
Postgres `ts_rank` lacks true IDF-saturated BM25 length normalization and treats financial tokens poorly out of the box. Using `rank_bm25.BM25Okapi` with a custom `tokenize_financial()` tokenizer preserves acronyms (`gnpa`, `o2c`, `cet1`) and collapses Indian comma-grouped numbers (`1,62,990` → `162990`). On our 37 held-out golden queries, `BM25Okapi` alone achieved `0.7568 Recall@5` in `4.46 ms`, beating dense `pgvector` by `+10.82 pts`.

**2. Your cross-encoder reranker actually *hurt* Recall@5 in Step 3. Why keep it, and why not hide that result?**  
On Dev-30, `Hybrid RRF` hit `0.9333 Recall@5` in `48.5 ms`, while `BAAI/bge-reranker-base` dropped to `0.8833` at `5,693.5 ms` (`117×` slower). Per-query logs revealed the reranker *improved* rank #1 on 8 queries but demoted pipe-delimited Markdown tables on 2 queries (`dev_15`, `dev_24`) due to `512`-token truncation and prose pretraining bias. Keeping it optional and defaulting to `hybrid_rrf` shows evidence-driven engineering instead of blindly following RAG hype.

**3. Why did `hybrid_rrf` win Dev-30 (`0.9333`) while pure `bm25` edged Golden-37 (`0.7568` vs `0.7027`)?**  
Because we strictly separated dev and golden sets, we observed real distribution shift: Dev-30 had 8 company-filtered queries and balanced prose/table lookups, whereas Golden-37 is entirely unfiltered across 643 pages and rich in exact financial terms and cross-company comparisons where exact lexical overlap is unusually strong. In a next iteration, I'd test weighted RRF (`BM25` weight > `Dense`) or score-thresholded fallback on the dev set.

**4. Why is an AST allowlist safer than a regex blocklist around `eval()`?**  
Python `eval()` blocklists are routinely bypassed via object-graph traversal (`().__class__.__base__.__subclasses__()`, `yoy_growth.__globals__`), comprehensions, or DoS bombs (`9**9**9`, `1<<100000`). Walking `ast.parse(..., mode="eval")` with an explicit node allowlist, rejecting non-numeric constants (`bool`/`str`/`None`), rejecting keyword/starred args, and bounding AST depth (`20`), node count (`120`), exponent (`100`), and magnitude (`1e18`) blocked **42/42 (100%)** adversarial payloads. Even redundant parentheses collapsed during `ast.parse`, which our test suite caught and strengthened to nested `abs(...)` calls.

**5. Your live eval got 100% Citation & Numeric Groundedness, yet 81.08% Answer Accuracy. How is that possible?**  
Because **groundedness ≠ semantic correctness**. On `g02`, the agent retrieved Infosys p.24 (`₹54,249 cr` working capital) and reported it faithfully instead of FCF (`₹34,549 cr` on p.16). On `g12`, it cited HDFC Bank's *EOP advances under management* (`27,733 bn` on p.9) instead of balance-sheet *net advances* (`26,196 bn` on p.6). Rule 6 guarantees the model never *fabricates* numbers — improving the remaining gap requires sharper metric/line-item disambiguation during retrieval or schema-guided table selection.

**6. How does Rule 5 cell-level provenance work, and what happens when units conflict?**  
When the agent calls `python_calc`, it passes `OperandProvenance` records containing `(value, doc_id, page_num, row_label, column, statement_type, unit, period)`. `verify_operands_against_tables()` hydrates the exact `page_tables` row from PostgreSQL, confirms every operand's number exists on that page, confirms every non-structural literal in the expression traces to an operand, and flags mixed monetary units (e.g., `INR_crore` vs `INR_billion`). On `demo_02_yoy_calc`, `yoy_growth(973.04, 854.08)` returned `provenance_verified=True` against ICICI Bank p.44.

**7. Why didn't your SSE endpoint stream raw LLM tokens directly?**  
In financial QA, streaming raw tokens risks flashing an unverified or hallucinated figure before the post-generation verifier can reject and retry it. Instead, `POST /query/stream` bridges live `status` and `tool` execution events from the worker thread to an `asyncio.Queue` via `loop.call_soon_threadsafe(...)`, runs Rule 6 verification first, and streams `token` chunks **only after** verification passes.

**8. How do you prevent blocking FastAPI's async event loop when running `psycopg`, `BM25`, and `LangGraph`?**  
All three are synchronous/blocking. Running them inside `async def` handlers stalls concurrent requests like `/health`. We offload every blocking call into worker threads via `asyncio.to_thread(...)` wrapped in `asyncio.wait_for(..., timeout=...)`, returning HTTP `504` on timeouts. Our integration test confirms `/health` responds in `< 200 ms` even while a `450 ms` blocking `/query` runs concurrently.

**9. How does your CI avoid flaky LLM costs while still testing real retrieval and tools?**  
Every `agent_node` call computes a canonical `SHA-256` `prompt_hash` over serialized messages + sorted tool names. By stripping volatile `latency_ms` from the `ToolMessage` returned to the LLM (keeping it only in `tool_trace`), prompts are 100% deterministic. GitHub Actions boots a real `pgvector/pgvector:pg16` service, imports the `1.0 MB` `corpus_snapshot.json.gz` with fresh local BGE embeddings, runs `pytest`, and executes `golden_eval.py --replay offline_replay.jsonl` live against DB/BM25/calculator/verifier with `154/0` prompt-hash hits/misses at `$0.00` cost.

**10. What happens if the LLM stubbornly hallucinates citations past `max_retries`?**  
`verify_node` appends exact `report.failure_reasons` and retries up to `max_retries=2`. If it still fails, it routes to `refuse_node`. During Step 5 testing we caught a subtle bug where `refuse_node` echoed raw failure strings (containing `[fake_doc, p.999]`), causing `verify_answer` to flag the refusal itself! We fixed it to store diagnostics in `refusal_reason` while emitting a clean user-facing refusal message.

**11. Why report 95% Wilson confidence intervals instead of plain percentages?**  
On `n=45` (or `n=7` for comparisons), a single query shifts accuracy by `2.2%` (or `14.3%`). Wilson score intervals give honest bounds without the small-sample artifacts of normal approximations — e.g., `84.44%` (38/45) has a 95% Wilson CI of `[0.7122, 0.9225]`, and `100.00%` (8/8) refusal accuracy has `[0.6756, 1.0000]`.

**12. How did you handle PDF extraction imperfections in real corporate reports?**  
Real Indian annual reports and decks aren't clean textbook tables: Infosys p.31 encoded `₹` as a backtick `` ` `` (causing unit tagging as `percent`), RIL p.20 missed an unboxed left row-label column, and Wipro's 5-page visual datasheet returned 0 ruled tables. Instead of hiding those flaws or replacing them with toy PDFs, we kept `table_markdown` + `page_text_chunks` fallback in `get_table_page`, ran retrieval and evals directly on the real 643-page corpus, and surfaced exact extraction metrics (`210/323` typed tables, `121/323` unit-tagged).
