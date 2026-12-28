"""Typed application configuration loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["azure_openai", "gemini", "openai", "groq"]
EmbeddingProvider = Literal["local", "azure_openai", "gemini", "openai"]


class Settings(BaseSettings):
    """Runtime settings for FinDoc-Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider selection
    llm_provider: LLMProvider = "azure_openai"

    # Azure OpenAI (default recommendation)
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4.1-mini"
    azure_openai_api_version: str = "2025-01-01-preview"

    # Google Gemini (fallback)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # OpenAI (optional)
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Groq (optional)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Embeddings (local sentence-transformers by default for zero-cost indexing & CI)
    embedding_provider: EmbeddingProvider = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)

    # Retrieval & Reranking
    reranker_model: str = "BAAI/bge-reranker-base"
    rrf_k: int = Field(default=60, gt=0)
    retrieval_candidate_k: int = Field(default=20, gt=0)

    # PostgreSQL + pgvector
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5433, gt=0, le=65535)
    postgres_db: str = "findoc"
    postgres_user: str = "findoc"
    postgres_password: str = "findoc_dev_password"

    # FastAPI service
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, gt=0, le=65535)
    rate_limit_requests: int = Field(default=30, gt=0)
    rate_limit_window_seconds: int = Field(default=60, gt=0)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)

    @property
    def database_url(self) -> str:
        """Build a URL-safe PostgreSQL connection URI."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql://{user}:{password}@{self.postgres_host}:"
            f"{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
