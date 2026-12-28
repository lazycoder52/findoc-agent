"""Local sentence-transformers embedder (default: BAAI/bge-small-en-v1.5, 384-dim)."""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from findoc.config import Settings, get_settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalBGEEmbedder:
    """Thin wrapper over SentenceTransformer with normalized embeddings and BGE query prefix."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._is_bge = "bge" in model_name.lower()
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Encode document chunks into L2-normalized float vectors."""
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode a search query with the BGE retrieval instruction prefix."""
        text = f"{BGE_QUERY_PREFIX}{query}" if self._is_bge else query
        embedding = self._model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding[0].tolist()


@lru_cache(maxsize=2)
def _cached_embedder(model_name: str) -> LocalBGEEmbedder:
    return LocalBGEEmbedder(model_name=model_name)


def get_embedder(settings: Settings | None = None) -> LocalBGEEmbedder:
    """Return a cached LocalBGEEmbedder configured by Settings."""
    cfg = settings or get_settings()
    return _cached_embedder(cfg.embedding_model)
