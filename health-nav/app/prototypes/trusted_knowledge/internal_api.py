from __future__ import annotations

import httpx

from app.config import settings
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeChunk


def _headers(trace_id: str | None = None) -> dict[str, str]:
    headers = {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }
    if trace_id:
        headers["x-trace-id"] = trace_id
    return headers


async def fetch_indexable_trusted_chunks(
    *,
    limit: int,
    offset: int = 0,
    trace_id: str | None = None,
) -> list[TrustedKnowledgeChunk]:
    url = f"{settings.peerliv_api_base}/api/internal/ai/trusted-knowledge/index-candidates"
    payload = {"limit": limit, "offset": offset}

    async with httpx.AsyncClient(
        timeout=30.0,
        verify=settings.internal_api_verify_ssl,
        follow_redirects=True,
    ) as client:
        try:
            response = await client.post(url, json=payload, headers=_headers(trace_id))
            response.raise_for_status()
        except httpx.ConnectTimeout as exc:
            raise RuntimeError(
                "Timed out connecting to the PeerLiv .NET API at "
                f"{settings.peerliv_api_base}."
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeError(
                "Could not connect to the PeerLiv .NET API at "
                f"{settings.peerliv_api_base}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = " Check PEERLIV_INTERNAL_API_TOKEN." if exc.response.status_code == 401 else ""
            raise RuntimeError(
                "PeerLiv .NET API returned "
                f"HTTP {exc.response.status_code} for {url}.{detail}"
            ) from exc
        data = response.json()

    return [TrustedKnowledgeChunk.from_api(item) for item in data.get("items", [])]
