"""Thread-safe per-IP rate limiter and structured JSON request logging middleware."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

logger = logging.getLogger("findoc.api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class InMemoryRateLimiter:
    """Thread-safe sliding-window per-IP rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, client_ip: str) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)` for the given client IP."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(client_ip, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(bucket[0] + self.window_seconds - now))
                return False, retry_after
            bucket.append(now)
            return True, 0


def get_client_ip(request: Request) -> str:
    """Extract client IP address safely without trusting arbitrary spoofed headers."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class StructuredLoggingMiddleware(BaseHTTPMiddleware):
    """Emits one structured JSON log line per request and attaches `X-Request-ID`."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_payload = {
                "timestamp": datetime.now(UTC).isoformat(),
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": latency_ms,
                "client_ip": get_client_ip(request),
            }
            logger.info(json.dumps(log_payload))
