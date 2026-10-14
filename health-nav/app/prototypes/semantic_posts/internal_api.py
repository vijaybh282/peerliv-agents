from __future__ import annotations

import time
from collections.abc import Sequence

import httpx

from app.config import settings
from app.prototypes.semantic_posts.models import IndexablePost
from app.prototypes.semantic_posts.plain_text import make_excerpt


def _headers(trace_id: str | None = None) -> dict[str, str]:
    headers = {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }
    if trace_id:
        headers["x-trace-id"] = trace_id
    return headers


VISIBLE_IDS_BATCH_SIZE = 500


def fetch_visible_post_ids(
    post_ids: Sequence[str],
    *,
    trace_id: str | None = None,
    timeout: float | None = None,
) -> set[str] | None:
    """Which of these post ids are still visible to members, according to the PeerLiv API.

    Returns ``None`` when the API cannot be asked (network error, bad token), so callers can decide
    whether to fail open. A post id the API does not return is deleted, removed or unpublished.
    """
    ids = [str(post_id) for post_id in dict.fromkeys(post_ids) if str(post_id).strip()]
    if not ids:
        return set()

    url = f"{settings.peerliv_api_base}/api/internal/ai/posts/visible-ids"
    visible: set[str] = set()
    try:
        with httpx.Client(
            timeout=timeout or settings.post_visibility_timeout_seconds,
            verify=settings.internal_api_verify_ssl,
            follow_redirects=True,
        ) as client:
            for start in range(0, len(ids), VISIBLE_IDS_BATCH_SIZE):
                response = client.post(
                    url,
                    json={"postIds": ids[start : start + VISIBLE_IDS_BATCH_SIZE]},
                    headers=_headers(trace_id),
                )
                response.raise_for_status()
                visible.update(str(item) for item in response.json().get("visibleIds", []))
    except (httpx.HTTPError, ValueError):
        return None
    return visible


async def fetch_indexable_posts(
    *,
    limit: int,
    offset: int = 0,
    community_id: str | None = None,
    post_id: str | int | None = None,
    after_post_id: int | None = None,
    trace_id: str | None = None,
) -> list[IndexablePost]:
    """One page of posts to index.

    Pass ``after_post_id`` (0 for the first page, then the last id returned) to page by id, which
    stays correct if posts are added or removed during a long rebuild; ``offset`` is ignored then.
    """
    url = f"{settings.peerliv_api_base}/api/internal/ai/posts/index-candidates"
    payload = {
        "communityId": community_id,
        "limit": limit,
        "offset": offset,
        "postId": int(post_id) if post_id is not None and str(post_id).isdigit() else None,
        "afterPostId": after_post_id,
        "includeReplies": settings.index_post_replies,
    }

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
                f"{settings.peerliv_api_base}. Start the API, verify "
                f"{settings.peerliv_api_base}/health responds, or pass "
                "--api-base with the reachable local API URL."
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeError(
                "Could not connect to the PeerLiv .NET API at "
                f"{settings.peerliv_api_base}. Start the API, verify "
                f"{settings.peerliv_api_base}/health responds, or pass "
                "--api-base with the reachable local API URL. For a self-signed "
                "dev certificate set INTERNAL_API_VERIFY_SSL=false."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise RuntimeError(
                "Connected to the PeerLiv .NET API, but the request timed out. "
                "Check that the API has completed startup and can reach its database."
            ) from exc
        except httpx.RemoteProtocolError as exc:
            raise RuntimeError(
                "The PeerLiv .NET API closed the connection before sending a response. "
                "Check the URL scheme and port: use http://localhost:5169 for the HTTP "
                "launch URL, or https://localhost:7025 for the HTTPS launch URL."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = ""
            if exc.response.status_code == 401:
                detail = " Check PEERLIV_INTERNAL_API_TOKEN."
            raise RuntimeError(
                "PeerLiv .NET API returned "
                f"HTTP {exc.response.status_code} for {url}.{detail}"
            ) from exc
        data = response.json()

    return [IndexablePost.from_api(item) for item in data.get("items", [])]


async def fetch_current_search(
    *,
    query: str,
    limit: int,
    community_id: str | None = None,
    trace_id: str | None = None,
) -> list[dict]:
    url = f"{settings.peerliv_api_base}/api/internal/ai/posts/search"
    payload = {"query": query, "communityId": community_id, "limit": limit}
    started_at = time.perf_counter()

    async with httpx.AsyncClient(
        timeout=15.0,
        verify=settings.internal_api_verify_ssl,
        follow_redirects=True,
    ) as client:
        try:
            response = await client.post(url, json=payload, headers=_headers(trace_id))
            response.raise_for_status()
        except httpx.ConnectTimeout as exc:
            raise RuntimeError(
                "Timed out connecting to the PeerLiv .NET API at "
                f"{settings.peerliv_api_base}. Start the API, verify "
                f"{settings.peerliv_api_base}/health responds, or pass "
                "--api-base with the reachable local API URL."
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeError(
                "Could not connect to the PeerLiv .NET API at "
                f"{settings.peerliv_api_base}. Start the API, verify "
                f"{settings.peerliv_api_base}/health responds, or pass "
                "--api-base with the reachable local API URL."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise RuntimeError(
                "Connected to the PeerLiv .NET API, but the request timed out. "
                "Check that the API has completed startup and can reach its database."
            ) from exc
        except httpx.RemoteProtocolError as exc:
            raise RuntimeError(
                "The PeerLiv .NET API closed the connection before sending a response. "
                "Check the URL scheme and port: use http://localhost:5169 for the HTTP "
                "launch URL, or https://localhost:7025 for the HTTPS launch URL."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = ""
            if exc.response.status_code == 401:
                detail = " Check PEERLIV_INTERNAL_API_TOKEN."
            raise RuntimeError(
                "PeerLiv .NET API returned "
                f"HTTP {exc.response.status_code} for {url}.{detail}"
            ) from exc
        data = response.json()

    elapsed_ms = round((time.perf_counter() - started_at) * 1000)
    return [
        {
            "postId": item.get("postId"),
            "title": item.get("title"),
            "excerpt": make_excerpt(item.get("excerpt")),
            "communityId": item.get("communityId"),
            "communityName": item.get("communityName"),
            "latencyMs": elapsed_ms,
        }
        for item in data.get("items", [])
    ]
