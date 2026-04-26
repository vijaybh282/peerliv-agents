from typing import Any

from shared.config_base import PeerLivBaseSettings


def get_llm(settings: PeerLivBaseSettings) -> dict[str, Any]:
    return {
        "provider": "azure-openai",
        "deployment": settings.azure_openai_deployment,
        "api_version": settings.azure_openai_api_version,
    }


def get_embedding_llm(settings: PeerLivBaseSettings) -> dict[str, Any]:
    return {
        "provider": "azure-openai",
        "deployment": settings.azure_openai_embedding_deployment,
        "api_version": settings.azure_openai_api_version,
    }
