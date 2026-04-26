from typing import Any

from shared.config_base import PeerLivBaseSettings
from shared.internal_api.client import get_client


def fetch_indexable_posts(settings: PeerLivBaseSettings) -> list[dict[str, Any]]:
    with get_client(settings) as client:
        response = client.get("/internal/posts/indexable")
        response.raise_for_status()
        return response.json()


def search_posts(settings: PeerLivBaseSettings, query: str) -> list[dict[str, Any]]:
    with get_client(settings) as client:
        response = client.get("/internal/posts/search", params={"q": query})
        response.raise_for_status()
        return response.json()
