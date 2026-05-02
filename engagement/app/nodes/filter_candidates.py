from app.config import settings
from app.schemas.state import EngagementState
from shared.mcp_client import call_mcp_tool


async def filter_candidates(state: EngagementState) -> dict:
    if not state.candidates:
        return {"filtered_candidates": []}

    filtered = []
    for candidate in state.candidates[:5]:
        data = await call_mcp_tool(
            server_url=settings.mcp_server_url,
            service_token=settings.mcp_service_token,
            tool_name="get_member_notification_cooldown",
            arguments={"user_id": candidate.user_id},
            timeout=5.0,
            verify_ssl=settings.mcp_verify_ssl,
        )
        if data.get("notifiedWithinDays", 0) < 3:
            filtered.append(candidate)

    return {"filtered_candidates": filtered[:2]}
