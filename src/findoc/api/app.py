"""Async FastAPI service for FinDoc-Agent with SSE streaming, rate limiting, and demo UI."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from findoc.agent.graph import AgentResponse, FinDocAgent
from findoc.agent.tools import fetch_page_chunks, fetch_page_tables, list_indexed_documents
from findoc.api.middleware import InMemoryRateLimiter, StructuredLoggingMiddleware, get_client_ip
from findoc.api.schemas import (
    CalcTraceSummary,
    DocumentsResponse,
    DocumentSummary,
    HealthResponse,
    PageDetailResponse,
    QueryRequest,
    QueryResponse,
    VerificationSummary,
)
from findoc.config import Settings, get_settings
from findoc.db import check_db
from findoc.retrieval import HybridRetriever

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def _to_query_response(request_id: str, resp: AgentResponse) -> QueryResponse:
    return QueryResponse(
        request_id=request_id,
        query=resp.query,
        answer=resp.answer,
        refused=resp.refused,
        refusal_reason=resp.refusal_reason,
        citations=resp.citations,
        verification=VerificationSummary(
            passed=resp.verification.passed,
            is_refusal=resp.verification.is_refusal,
            citation_grounded_ratio=resp.verification.citation_grounded_ratio,
            numeric_grounded_ratio=resp.verification.numeric_grounded_ratio,
            ungrounded_numbers=resp.verification.ungrounded_numbers,
            failure_reasons=resp.verification.failure_reasons,
        ),
        tool_trace=resp.tool_trace,
        calc_results=[
            CalcTraceSummary(
                expression=c.expression,
                formatted=c.formatted,
                value=c.value,
                provenance_verified=c.provenance_verified,
                unit_warnings=c.unit_warnings,
            )
            for c in resp.calc_results
        ],
        retries_used=resp.retries_used,
        latency_ms=resp.latency_ms,
        token_usage=resp.token_usage,
        llm_provider=resp.llm_provider,
        llm_model=resp.llm_model,
    )


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunk_answer_tokens(text: str, words_per_chunk: int = 4) -> list[str]:
    words = text.split(" ")
    if not words:
        return []
    chunks: list[str] = []
    for i in range(0, len(words), words_per_chunk):
        piece = " ".join(words[i : i + words_per_chunk])
        if i + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks


def _classify_upstream_error(exc: Exception) -> tuple[int, str, dict[str, str]]:
    """Map upstream LLM exceptions to clean JSON HTTP responses without leaking tracebacks."""
    status_code = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if status_code == 429 or "ratelimit" in name or "rate limit" in msg or "429" in msg:
        return (
            429,
            "Upstream LLM rate limit exceeded. Please retry shortly.",
            {"Retry-After": "5"},
        )
    return 502, "Upstream LLM service error.", {}


def create_app(
    *,
    settings: Settings | None = None,
    agent_factory: Callable[[], FinDocAgent] | None = None,
    rate_limit_requests: int | None = None,
    rate_limit_window_seconds: int | None = None,
    request_timeout_seconds: float | None = None,
) -> FastAPI:
    """Build and configure a FastAPI application instance."""
    cfg = settings or get_settings()
    rl_max = rate_limit_requests if rate_limit_requests is not None else cfg.rate_limit_requests
    rl_win = (
        rate_limit_window_seconds
        if rate_limit_window_seconds is not None
        else cfg.rate_limit_window_seconds
    )
    timeout_s = (
        request_timeout_seconds
        if request_timeout_seconds is not None
        else cfg.request_timeout_seconds
    )

    api = FastAPI(
        title="FinDoc-Agent API",
        description="Multi-Document Financial Hybrid-RAG & Tool-Calling Agent",
        version="0.1.0",
    )
    api.add_middleware(StructuredLoggingMiddleware)

    @api.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:16])
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    api.state.settings = cfg
    api.state.rate_limiter = InMemoryRateLimiter(max_requests=rl_max, window_seconds=rl_win)
    api.state.timeout_seconds = timeout_s
    api.state.agent_factory = agent_factory
    api.state.retriever: HybridRetriever | None = None
    api.state.agent: FinDocAgent | None = None
    api.state.agent_lock = threading.Lock()
    api.state.demo_html = (
        _STATIC_INDEX.read_text(encoding="utf-8") if _STATIC_INDEX.is_file() else None
    )

    def get_agent() -> FinDocAgent:
        with api.state.agent_lock:
            if api.state.agent is None:
                if api.state.agent_factory is not None:
                    api.state.agent = api.state.agent_factory()
                else:
                    if api.state.retriever is None:
                        api.state.retriever = HybridRetriever(cfg)
                    api.state.agent = FinDocAgent(settings=cfg, retriever=api.state.retriever)
            return api.state.agent

    def enforce_rate_limit(request: Request) -> JSONResponse | None:
        client_ip = get_client_ip(request)
        allowed, retry_after = api.state.rate_limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please retry after cooldown.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        return None

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo_ui() -> HTMLResponse:
        if api.state.demo_html is None:
            raise HTTPException(status_code=404, detail="Demo UI not found.")
        return HTMLResponse(content=api.state.demo_html)

    @api.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        try:
            db_info = await asyncio.wait_for(
                asyncio.to_thread(check_db, cfg),
                timeout=min(timeout_s, 10.0),
            )
            counts = db_info.get("counts", {})
            status_val = "ok" if db_info.get("status") == "ok" else "degraded"
            return HealthResponse(
                status=status_val,
                postgres_version=str(db_info.get("postgres_version"))
                if db_info.get("postgres_version")
                else None,
                pgvector_version=str(db_info.get("pgvector_version"))
                if db_info.get("pgvector_version")
                else None,
                documents_indexed=int(counts.get("documents", 0)),
                chunks_indexed=int(counts.get("chunks", 0)),
                page_tables_indexed=int(counts.get("page_tables", 0)),
                llm_provider=cfg.llm_provider,
                embedding_model=cfg.embedding_model,
            )
        except Exception:
            return HealthResponse(
                status="degraded",
                llm_provider=cfg.llm_provider,
                embedding_model=cfg.embedding_model,
            )

    @api.get("/documents", response_model=DocumentsResponse)
    async def documents() -> DocumentsResponse:
        docs_raw = await asyncio.wait_for(
            asyncio.to_thread(list_indexed_documents, cfg),
            timeout=timeout_s,
        )
        summaries = [DocumentSummary.model_validate(d) for d in docs_raw]
        companies = sorted({d.company for d in summaries})
        return DocumentsResponse(
            documents_total=len(summaries),
            total_pages=sum(d.page_count for d in summaries),
            total_chunks=sum(d.chunks for d in summaries),
            total_page_tables=sum(d.page_tables for d in summaries),
            companies=companies,
            documents=summaries,
        )

    @api.get("/documents/{doc_id}/pages/{page_num}", response_model=PageDetailResponse)
    async def page_detail(doc_id: str, page_num: int) -> PageDetailResponse:
        if page_num <= 0:
            raise HTTPException(status_code=400, detail="page_num must be positive.")
        tables, chunks = await asyncio.wait_for(
            asyncio.gather(
                asyncio.to_thread(fetch_page_tables, doc_id, page_num, cfg),
                asyncio.to_thread(fetch_page_chunks, doc_id, page_num, cfg),
            ),
            timeout=timeout_s,
        )
        if not tables and not chunks:
            raise HTTPException(
                status_code=404,
                detail=f"No indexed content found for {doc_id} p.{page_num}.",
            )
        return PageDetailResponse(
            doc_id=doc_id,
            page_num=page_num,
            tables=[
                {
                    "table_index": t["table_index"],
                    "section": t["section"],
                    "statement_type": t["statement_type"],
                    "unit": t["unit"],
                    "period": t["period"],
                    "table_markdown": t["table_markdown"],
                }
                for t in tables
            ],
            chunks=[
                {
                    "chunk_index": c.chunk_index,
                    "chunk_type": c.chunk_type,
                    "section": c.section,
                    "content": c.content,
                }
                for c in chunks
            ],
        )

    @api.post("/query", response_model=QueryResponse)
    async def query_endpoint(payload: QueryRequest, request: Request) -> Any:
        limited = enforce_rate_limit(request)
        if limited is not None:
            return limited

        request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:16])
        effective_query = payload.query
        if payload.company and payload.company.lower() not in effective_query.lower():
            effective_query = f"[{payload.company} {payload.fiscal_year or ''}] {effective_query}"
        try:
            agent = await asyncio.wait_for(
                asyncio.to_thread(get_agent),
                timeout=timeout_s,
            )
            resp = await asyncio.wait_for(
                asyncio.to_thread(agent.run, effective_query),
                timeout=timeout_s,
            )
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Query execution exceeded timeout ({timeout_s}s).",
            ) from exc
        except Exception as exc:
            status_code, detail, extra_headers = _classify_upstream_error(exc)
            headers = {"X-Request-ID": request_id, **extra_headers}
            return JSONResponse(
                status_code=status_code,
                content={"detail": detail, "request_id": request_id},
                headers=headers,
            )

        return _to_query_response(request_id, resp)

    @api.post("/query/stream")
    async def query_stream_endpoint(payload: QueryRequest, request: Request) -> Any:
        limited = enforce_rate_limit(request)
        if limited is not None:
            return limited

        request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:16])
        effective_query = payload.query
        if payload.company and payload.company.lower() not in effective_query.lower():
            effective_query = f"[{payload.company} {payload.fiscal_year or ''}] {effective_query}"
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def on_event(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        async def run_worker() -> AgentResponse:
            try:
                agent = await asyncio.to_thread(get_agent)
                return await asyncio.to_thread(agent.run, effective_query, on_event=on_event)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def event_generator() -> AsyncIterator[str]:
            yield _format_sse(
                "status",
                {
                    "stage": "start",
                    "request_id": request_id,
                    "message": "Request accepted. Starting verification pipeline...",
                },
            )
            task = asyncio.create_task(asyncio.wait_for(run_worker(), timeout=timeout_s))
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=timeout_s)
                    except TimeoutError:
                        task.cancel()
                        yield _format_sse(
                            "error",
                            {"detail": f"Streaming query exceeded timeout ({timeout_s}s)."},
                        )
                        return
                    if item is None:
                        break
                    ev_name = str(item.get("event", "status"))
                    ev_data = {k: v for k, v in item.items() if k != "event"}
                    yield _format_sse(ev_name, ev_data)

                resp = await task
                q_resp = _to_query_response(request_id, resp)

                # Stream verified answer tokens ONLY after Rule 6 verification completes
                for token in _chunk_answer_tokens(q_resp.answer):
                    yield _format_sse("token", {"text": token})
                    await asyncio.sleep(0)

                yield _format_sse(
                    "citations",
                    {"citations": [c.model_dump() for c in q_resp.citations]},
                )
                yield _format_sse("done", q_resp.model_dump())
            except TimeoutError:
                yield _format_sse(
                    "error",
                    {"detail": f"Query execution exceeded timeout ({timeout_s}s)."},
                )
            except Exception as exc:
                _, detail, _ = _classify_upstream_error(exc)
                yield _format_sse("error", {"detail": detail, "request_id": request_id})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": request_id,
            },
        )

    return api


app = create_app()
