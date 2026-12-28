"""Async FastAPI service with SSE streaming, rate limiting, and demo UI."""

from findoc.api.app import app, create_app

__all__ = ["app", "create_app"]
