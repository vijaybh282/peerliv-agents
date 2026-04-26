from typing import Any

from shared.config_base import PeerLivBaseSettings
from shared.internal_api.client import get_client


def match_community(settings: PeerLivBaseSettings, query: str) -> list[dict[str, Any]]:
    with get_client(settings) as client:
        response = client.get("/internal/communities/match", params={"q": query})
        response.raise_for_status()
        return response.json()


def get_community_norms(settings: PeerLivBaseSettings, community_id: str) -> dict[str, Any]:
    with get_client(settings) as client:
        response = client.get(f"/internal/communities/{community_id}/norms")
        response.raise_for_status()
        return response.json()
