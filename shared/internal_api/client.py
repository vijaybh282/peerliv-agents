from collections.abc import Mapping

import httpx

from shared.config_base import PeerLivBaseSettings


def build_headers(settings: PeerLivBaseSettings) -> Mapping[str, str]:
    headers: dict[str, str] = {}
    if settings.peerliv_internal_api_token:
        headers["Authorization"] = f"Bearer {settings.peerliv_internal_api_token}"
    return headers


def get_client(settings: PeerLivBaseSettings) -> httpx.Client:
    return httpx.Client(
        base_url=settings.peerliv_api_base,
        headers=build_headers(settings),
        timeout=15.0,
    )
