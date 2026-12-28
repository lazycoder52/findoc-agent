"""Step 6 tests: FastAPI contracts, SSE streaming, rate limiting, timeouts, and non-blocking."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from findoc.agent import FinDocAgent, ScriptedReplayChatModel
from findoc.api import create_app


def _make_replay_agent() -> FinDocAgent:
    replay = ScriptedReplayChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "hybrid_search",
                        "args": {
                            "query": "ICICI Bank net interest income FY2025",
                            "company": "ICICI Bank",
                            "top_k": 3,
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "get_table_page",
                        "args": {"doc_id": "icici_fy25_investor_pres", "page_num": 7},
                    },
                    {
                        "id": "c3",
                        "name": "python_calc",
                        "args": {
                            "expression": "yoy_growth(811.65, 743.06)",
                            "operands": [
                                {
                                    "value": 811.65,
                                    "doc_id": "icici_fy25_investor_pres",
                                    "page_num": 7,
                                    "row_label": "Net interest income1",
                                    "column": "FY2025",
                                    "statement_type": "income_statement",
                                    "unit": "INR_billion",
                                    "period": "FY2025",
                                },
                                {
                                    "value": 743.06,
                                    "doc_id": "icici_fy25_investor_pres",
                                    "page_num": 7,
                                    "row_label": "Net interest income1",
                                    "column": "FY2024",
                                    "statement_type": "income_statement",
                                    "unit": "INR_billion",
                                    "period": "FY2024",
                                },
                            ],
                        },
                    },
                ],
            ),
            AIMessage(
                content=(
                    "ICICI Bank FY25 net interest income was ₹811.65 bn, up 9.23% YoY "
                    "from ₹743.06 bn in FY24 [icici_fy25_investor_pres, p.7]."
                )
            ),
        ]
    )
    return FinDocAgent(llm=replay)


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in raw_text.strip().split("\n\n"):
        lines = frame.strip().splitlines()
        ev_name = ""
        data_raw = ""
        for line in lines:
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if ev_name and data_raw:
            events.append((ev_name, json.loads(data_raw)))
    return events


def test_health_endpoint_live_db() -> None:
    app = create_app(agent_factory=_make_replay_agent)
    with TestClient(app) as client:
        res = client.get("/health")
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    data = res.json()
    assert data["status"] == "ok"
    assert data["pgvector_version"] is not None
    assert data["documents_indexed"] >= 8
    assert data["chunks_indexed"] >= 1000
    assert data["page_tables_indexed"] >= 200


def test_documents_and_page_detail_endpoints() -> None:
    app = create_app(agent_factory=_make_replay_agent)
    with TestClient(app) as client:
        docs_res = client.get("/documents")
        assert docs_res.status_code == 200
        docs_data = docs_res.json()
        assert docs_data["documents_total"] == 8
        assert docs_data["total_pages"] == 643
        assert "ICICI Bank" in docs_data["companies"]

        page_res = client.get("/documents/icici_fy25_investor_pres/pages/7")
        assert page_res.status_code == 200
        page_data = page_res.json()
        assert len(page_data["tables"]) >= 1
        assert page_data["tables"][0]["unit"] == "INR_billion"
        assert "811.65" in page_data["tables"][0]["table_markdown"]

        miss_res = client.get("/documents/icici_fy25_investor_pres/pages/9999")
        assert miss_res.status_code == 404


def test_demo_ui_served_at_root() -> None:
    app = create_app(agent_factory=_make_replay_agent)
    with TestClient(app) as client:
        res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "FinDoc-Agent" in res.text
    assert "/query/stream" in res.text


def test_post_query_returns_verified_response_and_trace() -> None:
    app = create_app(agent_factory=_make_replay_agent)
    with TestClient(app) as client:
        res = client.post(
            "/query",
            json={"query": "Calculate ICICI Bank NII YoY growth FY25"},
        )
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    data = res.json()
    assert data["refused"] is False
    assert data["verification"]["passed"] is True
    assert data["verification"]["citation_grounded_ratio"] == 1.0
    assert data["verification"]["numeric_grounded_ratio"] == 1.0
    assert data["citations"][0]["doc_id"] == "icici_fy25_investor_pres"
    assert [t["tool_name"] for t in data["tool_trace"]] == [
        "hybrid_search",
        "get_table_page",
        "python_calc",
    ]
    assert data["calc_results"][0]["provenance_verified"] is True


def test_post_query_stream_sse_protocol() -> None:
    app = create_app(agent_factory=_make_replay_agent)
    with TestClient(app) as client:
        res = client.post(
            "/query/stream",
            json={"query": "Calculate ICICI Bank NII YoY growth FY25"},
        )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    events = _parse_sse(res.text)
    names = [name for name, _ in events]
    assert "status" in names
    assert "tool" in names
    assert "token" in names
    assert "citations" in names
    assert names[-1] == "done"
    done_payload = events[-1][1]
    assert done_payload["verification"]["passed"] is True
    streamed = "".join(data["text"] for name, data in events if name == "token")
    assert streamed == done_payload["answer"]


def test_rate_limiter_returns_429_per_ip() -> None:
    app = create_app(
        agent_factory=_make_replay_agent,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    )
    with TestClient(app) as client:
        r1 = client.post("/query", json={"query": "What was Tesla FY25 revenue?"})
        r2 = client.post("/query", json={"query": "What was Tesla FY25 revenue?"})
        r3 = client.post("/query", json={"query": "What was Tesla FY25 revenue?"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1


def test_request_timeout_returns_504() -> None:
    class SlowAgent:
        def run(self, query: str, *, on_event=None):  # noqa: ANN001
            time.sleep(0.5)
            raise AssertionError("Should have timed out")

    app = create_app(agent_factory=SlowAgent, request_timeout_seconds=0.15)
    with TestClient(app) as client:
        res = client.post("/query", json={"query": "Slow query test"})
    assert res.status_code == 504


def test_async_event_loop_stays_non_blocking() -> None:
    class BlockingAgent:
        def run(self, query: str, *, on_event=None):  # noqa: ANN001
            time.sleep(0.45)
            return _make_replay_agent().run("What was Tesla FY25 revenue?")

    app = create_app(agent_factory=BlockingAgent, request_timeout_seconds=5.0)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            slow_task = asyncio.create_task(
                client.post("/query", json={"query": "trigger slow thread"})
            )
            await asyncio.sleep(0.05)
            t0 = time.perf_counter()
            health_res = await client.get("/health")
            health_ms = (time.perf_counter() - t0) * 1000.0
            slow_res = await slow_task

        assert health_res.status_code == 200
        assert health_ms < 200.0, f"/health blocked event loop: {health_ms:.1f}ms"
        assert slow_res.status_code == 200

    asyncio.run(run())
