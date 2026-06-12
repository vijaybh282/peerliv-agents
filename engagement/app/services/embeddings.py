from __future__ import annotations

from app.config import settings
from app.services.llm import get_embedding_llm


def embed_query(query: str) -> list[float]:
    if not settings.azure_openai_endpoint:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT is required for engagement search.")
    if not settings.azure_openai_api_key:
        raise RuntimeError("AZURE_OPENAI_API_KEY is required for engagement search.")
    if not settings.azure_openai_embedding_deployment:
        raise RuntimeError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is required for engagement search.")

    return get_embedding_llm().embed_query(query)


async def embed_text(text: str) -> list[float]:
    return await get_embedding_llm().aembed_query(text)
