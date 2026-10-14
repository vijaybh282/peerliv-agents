import httpx
import logging
import time
from app.fastmcp_compat import Context
from app.config import settings
from app.auth import require_tool_caller
from app.services.langsmith_tracing import (
    add_current_run_metadata,
    safe_trace_fields,
    summarize_collection_output,
    traceable,
)

logger = logging.getLogger(__name__)

# Known community slugs — add new communities here as the platform grows
_KNOWN_COMMUNITIES = {
    "acne-skin", "acne_skin", "skin-acne", "pcos", "diabetes", "thyroid", "mental-health", "general"
}

_COMMUNITY_ALIASES = {
    "acne": "skin-acne",
    "acne skin": "skin-acne",
    "acne-skin": "skin-acne",
    "acne_skin": "skin-acne",
    "skin": "skin-acne",
    "skin acne": "skin-acne",
    "skin-acne": "skin-acne",
    "skin health": "skin-acne",
    "skincare": "skin-acne",
}

_HTTP_CLIENT: httpx.AsyncClient | None = None


def _internal_headers() -> dict:
    return {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }


def _health_nav_headers() -> dict:
    return {
        "x-service-token": settings.health_nav_token,
        "Content-Type": "application/json",
    }


def _http_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=4.0, verify=settings.internal_api_verify_ssl, follow_redirects=True
        )
    return _HTTP_CLIENT


def _validate_community_id(community_id: str) -> None:
    if community_id not in _KNOWN_COMMUNITIES:
        raise ValueError(
            f"Unknown community_id '{community_id}'. "
            f"Valid values: {sorted(_KNOWN_COMMUNITIES)}"
        )


def _normalize_community_id(community_id: str) -> str:
    key = " ".join((community_id or "").strip().lower().split())
    if key in _COMMUNITY_ALIASES:
        return _COMMUNITY_ALIASES[key]

    slug = key.replace("_", "-").replace(" ", "-")
    return _COMMUNITY_ALIASES.get(slug, slug)


@traceable(
    name="mcp:search_community_posts",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        query=inputs.get("query"),
        community_id=inputs.get("community_id"),
        limit=inputs.get("limit"),
    ),
    process_outputs=summarize_collection_output,
)
async def search_community_posts(
    query: str,
    community_id: str,
    limit: int = 5,
    ctx: Context = None,
) -> dict:
    """
    Search peer community posts by semantic similarity to a query.
    Finds relevant posts even when exact words don't match.
    RESTRICTED: health-nav-agent and engagement-agent only.

    Args:
        query: What to search for — use natural language
        community_id: Community slug e.g. 'pcos', 'diabetes', 'thyroid'
        limit: Max results to return (default 5)
    """
    community_id = _normalize_community_id(community_id)

    # Tenant-aware: validate community_id is a known community
    _validate_community_id(community_id)

    caller = require_tool_caller(ctx, "search_community_posts")
    add_current_run_metadata({"caller": caller})
    logger.info(
        "search_community_posts caller=%s community_id=%s query_length=%d",
        caller, community_id, len(query),
    )

    data = await _search_semantic_posts(query, community_id, limit)

    items = data.get("items", [])
    if not items:
        return {"items": [], "diagnostics": data.get("diagnostics", {})}

    return {
        "items": [
            {
                "postId":        item.get("postId"),
                "title":         item.get("title"),
                "excerpt":       item.get("excerpt"),
                "communityId":   item.get("communityId"),
                "communityName": item.get("communityName"),
                "source":        "qdrant",
            }
            for item in items
        ],
        "diagnostics": data.get("diagnostics", {}),
    }


async def _search_semantic_posts(query: str, community_id: str, limit: int) -> dict:
    url = f"{settings.health_nav_api_base.rstrip('/')}/v1/experimental/posts/search-semantic"
    started_at = time.perf_counter()
    try:
        response = await _http_client().post(
            url,
            json={"query": query, "community_id": community_id, "top_k": limit},
            headers=_health_nav_headers(),
        )
        response.raise_for_status()
        data = response.json()
        diagnostics = data.get("diagnostics") if isinstance(data, dict) else {}
        if isinstance(diagnostics, dict):
            diagnostics["mcpServerDurationMs"] = round((time.perf_counter() - started_at) * 1000)
            diagnostics["mcpSearchMode"] = "qdrant_semantic"
            diagnostics["fallbackUsed"] = False
            diagnostics["fallbackReason"] = None
        return data
    except httpx.TimeoutException as exc:
        fallback_reason = "semantic_endpoint_timeout"
        logger.warning(
            "Qdrant semantic post search timed out; falling back to SQL search community_id=%s error_type=%s",
            community_id,
            type(exc).__name__,
        )
    except Exception as exc:
        fallback_reason = type(exc).__name__
        logger.warning(
            "Qdrant semantic post search failed; falling back to SQL search community_id=%s error_type=%s",
            community_id,
            type(exc).__name__,
        )

    sql_started_at = time.perf_counter()
    sql_url = f"{settings.peerliv_api_base}/api/internal/ai/posts/search"
    response = await _http_client().post(
        sql_url,
        json={"query": query, "communityId": community_id, "limit": limit},
        headers=_internal_headers(),
    )
    response.raise_for_status()
    data = response.json()
    items = data.get("items", []) if isinstance(data, dict) else []
    return {
        "items": [
            {
                "postId": item.get("postId"),
                "title": item.get("title"),
                "excerpt": item.get("excerpt"),
                "communityId": item.get("communityId"),
                "communityName": item.get("communityName"),
            }
            for item in items
        ],
        "diagnostics": {
            "searchMode": "sql_fallback",
            "mcpSearchMode": "sql_fallback",
            "fallbackUsed": True,
            "fallbackReason": fallback_reason,
            "backendApiDurationMs": round((time.perf_counter() - sql_started_at) * 1000),
            "resultCount": len(items),
            "cacheHit": False,
        },
    }


@traceable(
    name="mcp:match_community",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(message=inputs.get("message")),
    process_outputs=summarize_collection_output,
)
async def match_community(
    message: str,
    ctx: Context = None,
) -> dict:
    """
    Find the most relevant community for a user message or health condition.
    Returns community name and slug.
    RESTRICTED: health-nav-agent only.

    Args:
        message: User message or condition description
    """
    caller = require_tool_caller(ctx, "match_community")
    add_current_run_metadata({"caller": caller})
    logger.info("match_community caller=%s message_length=%d", caller, len(message))

    url = f"{settings.peerliv_api_base}/api/internal/ai/community/match"
    r = await _http_client().post(
        url,
        json={"message": message},
        headers=_internal_headers(),
    )
    r.raise_for_status()
    return r.json()
