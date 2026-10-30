import httpx
import logging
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


@traceable(
    name="mcp:get_unanswered_posts",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        hours_old=inputs.get("hours_old"),
        limit=inputs.get("limit"),
        newest_first=inputs.get("newest_first"),
    ),
    process_outputs=summarize_collection_output,
)
async def get_unanswered_posts(
    hours_old: int = 48,
    limit: int = 20,
    newest_first: bool = False,
    ctx: Context = None,
) -> list[dict]:
    """
    Fetch posts with zero replies older than hours_old hours.
    Used by the engagement agent to find posts that need attention.
    RESTRICTED: engagement-agent only.

    Args:
        hours_old: Minimum age in hours (default 48)
        limit: Maximum posts to return (default 20)
    """
    caller = require_tool_caller(ctx, "get_unanswered_posts")
    add_current_run_metadata({"caller": caller})

    url = f"{settings.peerliv_api_base}/api/internal/engagement/unanswered"
    async with httpx.AsyncClient(timeout=10.0, verify=settings.internal_api_verify_ssl) as client:
        r = await client.get(
            url,
            params={"hoursOld": hours_old, "limit": limit, "newestFirst": newest_first},
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        r.raise_for_status()
        return r.json()


@traceable(
    name="mcp:get_member_recent_posts",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        user_id=inputs.get("user_id"),
        limit=inputs.get("limit"),
    ),
    process_outputs=summarize_collection_output,
)
async def get_member_recent_posts(
    user_id: int,
    limit: int = 5,
    ctx: Context = None,
) -> list[dict]:
    """
    Fetch recent post titles for a member — used for notification context.
    RESTRICTED: engagement-agent only.

    Args:
        user_id: The integer user ID
        limit: Max recent posts to return (default 5)
    """
    caller = require_tool_caller(ctx, "get_member_recent_posts")
    add_current_run_metadata({"caller": caller})

    url = f"{settings.peerliv_api_base}/api/internal/engagement/member/{user_id}/recent-posts"
    async with httpx.AsyncClient(timeout=5.0, verify=settings.internal_api_verify_ssl) as client:
        r = await client.get(
            url,
            params={"limit": limit},
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        r.raise_for_status()
        return r.json()


@traceable(
    name="mcp:get_member_notification_cooldown",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        user_id=inputs.get("user_id"),
    ),
    process_outputs=summarize_collection_output,
)
async def get_member_notification_cooldown(
    user_id: int,
    ctx: Context = None,
) -> dict:
    """
    Fetch recent notification cooldown status for a member.
    RESTRICTED: engagement-agent only.

    Args:
        user_id: The integer user ID
    """
    caller = require_tool_caller(ctx, "get_member_notification_cooldown")
    add_current_run_metadata({"caller": caller})

    url = (
        f"{settings.peerliv_api_base}"
        f"/api/internal/engagement/member/{user_id}/notification-cooldown"
    )
    async with httpx.AsyncClient(timeout=5.0, verify=settings.internal_api_verify_ssl) as client:
        r = await client.get(
            url,
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        r.raise_for_status()
        return r.json()
