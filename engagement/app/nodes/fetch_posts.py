from __future__ import annotations

from app.config import settings
from app.schemas.state import UnansweredPost
from shared.mcp_client import call_mcp_tool


async def fetch_unanswered_posts(state) -> dict:
    results = await call_mcp_tool(
        server_url=settings.mcp_server_url,
        service_token=settings.mcp_service_token,
        tool_name="get_unanswered_posts",
        arguments={
            "hours_old": settings.engagement_unanswered_hours_old,
            "limit": settings.engagement_unanswered_post_limit,
            "newest_first": False,
        },
        verify_ssl=settings.mcp_verify_ssl,
    )
    if not isinstance(results, list):
        raise RuntimeError("get_unanswered_posts returned an invalid response")
    return {"unanswered_posts": [UnansweredPost.model_validate(item) for item in results]}
