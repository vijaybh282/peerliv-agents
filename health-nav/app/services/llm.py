from functools import lru_cache

from app.config import settings
from app.services.token_usage import get_current_token_callbacks


def _azure_openai_kwargs() -> dict:
    return {
        "azure_endpoint": settings.azure_openai_endpoint,
        "api_key": settings.azure_openai_api_key,
        "api_version": settings.azure_openai_api_version,
        "max_retries": 3,
        "request_timeout": 30.0,
    }


def get_llm(
    temperature: float = 0.2,
    *,
    deployment: str | None = None,
):
    from langchain_openai import AzureChatOpenAI

    callbacks = get_current_token_callbacks()
    return AzureChatOpenAI(
        **_azure_openai_kwargs(),
        azure_deployment=deployment or settings.azure_openai_deployment,
        temperature=temperature,
        callbacks=callbacks or None,
    )


@lru_cache(maxsize=1)
def get_embedding_llm():
    from langchain_openai import AzureOpenAIEmbeddings

    kwargs = {
        **_azure_openai_kwargs(),
        "azure_deployment": settings.azure_openai_embedding_deployment,
        "model": settings.azure_openai_embedding_model,
        "chunk_size": settings.qdrant_embedding_batch_size,
    }

    dimensions = (settings.azure_openai_embedding_dimensions or "").strip()
    if dimensions:
        kwargs["dimensions"] = int(dimensions)

    return AzureOpenAIEmbeddings(
        **kwargs,
    )


def clear_embedding_llm_cache() -> None:
    get_embedding_llm.cache_clear()
