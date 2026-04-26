from typing import Any

from shared.config_base import PeerLivBaseSettings
from shared.internal_api.client import get_client


def fetch_author_context(settings: PeerLivBaseSettings, author_id: str) -> dict[str, Any]:
    with get_client(settings) as client:
        response = client.get(f"/internal/moderation/authors/{author_id}")
        response.raise_for_status()
        return response.json()


def post_decision(settings: PeerLivBaseSettings, payload: dict[str, Any]) -> dict[str, Any]:
    with get_client(settings) as client:
        response = client.post("/internal/moderation/decisions", json=payload)
        response.raise_for_status()
        return response.json()
