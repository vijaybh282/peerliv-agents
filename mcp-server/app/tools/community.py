import httpx
import logging
from app.fastmcp_compat import Context
from app.config import settings
from app.auth import require_caller
from app.services.langsmith_tracing import (
    add_current_run_metadata,
    safe_trace_fields,
    summarize_collection_output,
    traceable,
)

logger = logging.getLogger(__name__)

# Known community slugs — add new communities here as the platform grows
_KNOWN_COMMUNITIES = {
    "acne-skin", "acne_skin", "pcos", "diabetes", "thyroid", "mental-health", "general"
}

_COMMUNITY_ALIASES = {
    "acne": "acne-skin",
    "acne skin": "acne-skin",
    "acne_skin": "acne-skin",
    "skin": "acne-skin",
    "skin health": "acne-skin",
    "skincare": "acne-skin",
}

_ALL_AGENTS = ["health-nav-agent", "moderation-agent", "engagement-agent"]


def _internal_headers() -> dict:
    return {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }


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
) -> list[dict]:
    """
    Search peer community posts by semantic similarity to a query.
    Finds relevant posts even when exact words don't match.
    Available to all agents.

    Args:
        query: What to search for — use natural language
        community_id: Community slug e.g. 'pcos', 'diabetes', 'thyroid'
        limit: Max results to return (default 5)
    """
    community_id = _normalize_community_id(community_id)

    # Tenant-aware: validate community_id is a known community
    _validate_community_id(community_id)

    caller = require_caller(ctx, allowed=_ALL_AGENTS)
    add_current_run_metadata({"caller": caller})
    logger.info(
        "search_community_posts caller=%s community_id=%s query_length=%d",
        caller, community_id, len(query),
    )

    url = f"{settings.peerliv_api_base}/api/internal/ai/posts/search"
    async with httpx.AsyncClient(timeout=10.0, verify=False) as client:
        r = await client.post(
            url,
            json={"query": query, "communityId": community_id, "limit": limit},
            headers=_internal_headers(),
        )
        r.raise_for_status()
        data = r.json()

    items = data.get("items", [])
    if not items:
        return []

    return [
        {
            "postId":        item.get("postId"),
            "title":         item.get("title"),
            "excerpt":       item.get("excerpt"),
            "communityName": item.get("communityName"),
        }
        for item in items
    ]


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
    Available to all agents.

    Args:
        message: User message or condition description
    """
    caller = require_caller(ctx, allowed=_ALL_AGENTS)
    add_current_run_metadata({"caller": caller})
    logger.info("match_community caller=%s message_length=%d", caller, len(message))

    url = f"{settings.peerliv_api_base}/api/internal/ai/community/match"
    async with httpx.AsyncClient(timeout=10.0, verify=False) as client:
        r = await client.post(
            url,
            json={"message": message},
            headers=_internal_headers(),
        )
        r.raise_for_status()
        return r.json()
