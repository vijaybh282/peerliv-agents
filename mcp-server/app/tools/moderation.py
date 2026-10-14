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
    name="mcp:get_author_context",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        user_id=inputs.get("user_id"),
    ),
    process_outputs=summarize_collection_output,
)
async def get_author_context(
    user_id: int,
    ctx: Context = None,
) -> dict:
    """
    Fetch moderation-relevant author history for a user.
    Returns post count, warning count, prior violations, distress signal count.
    RESTRICTED: moderation-agent only.

    Args:
        user_id: The integer user ID from the PeerLiv database
    """
    caller = require_tool_caller(ctx, "get_author_context")
    add_current_run_metadata({"caller": caller})

    url = f"{settings.peerliv_api_base}/api/internal/moderation/author/{user_id}"
    async with httpx.AsyncClient(timeout=8.0, verify=settings.internal_api_verify_ssl) as client:
        r = await client.get(
            url,
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        r.raise_for_status()
        return r.json()
