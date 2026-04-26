from __future__ import annotations

from collections.abc import Sequence

from app.config import settings
from app.services.llm import get_embedding_llm


def _build_embeddings_client():
    if not settings.azure_openai_endpoint:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT is required for semantic search.")
    if not settings.azure_openai_api_key:
        raise RuntimeError("AZURE_OPENAI_API_KEY is required for semantic search.")
    if not settings.azure_openai_embedding_deployment:
        raise RuntimeError(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT is required for the Qdrant prototype."
        )

    try:
        return get_embedding_llm()
    except ImportError as exc:
        raise RuntimeError(
            "langchain-openai is required. Install src/ai-python/requirements.txt."
        ) from exc


def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []

    embeddings = _build_embeddings_client()
    batch_size = max(settings.qdrant_embedding_batch_size, 1)
    vectors: list[list[float]] = []

    for index in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(list(texts[index : index + batch_size])))

    return vectors


def embed_query(query: str) -> list[float]:
    embeddings = _build_embeddings_client()
    return embeddings.embed_query(query)
