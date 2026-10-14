from app.config import settings
from app.fastmcp_compat import Context, get_http_headers

_TOKEN_MAP: dict[str, str] = {}

TOOL_POLICY: dict[str, set[str]] = {
    "search_community_posts": {"health-nav-agent", "engagement-agent"},
    "match_community": {"health-nav-agent"},
    "get_author_context": {"moderation-agent"},
    "get_unanswered_posts": {"engagement-agent"},
    "get_member_recent_posts": {"engagement-agent"},
    "get_member_notification_cooldown": {"engagement-agent"},
    "get_appointment_context": {"health-nav-agent"},
}


def _build_token_map() -> dict[str, str]:
    m = {}
    if settings.health_nav_token:
        m[settings.health_nav_token] = "health-nav-agent"
    if settings.moderation_token:
        m[settings.moderation_token] = "moderation-agent"
    if settings.engagement_token:
        m[settings.engagement_token] = "engagement-agent"
    return m


def init_auth() -> None:
    """Call once at startup after settings are loaded."""
    global _TOKEN_MAP
    _TOKEN_MAP = _build_token_map()


def get_caller_identity(ctx: Context | None) -> str | None:
    """
    Extracts the service token from the request context and returns
    the agent identity string, or None if not authenticated.
    """
    token = get_http_headers(ctx, include={"x-service-token"}).get("x-service-token", "")
    return _TOKEN_MAP.get(token)


def require_caller(ctx: Context | None, allowed: list[str]) -> str:
    """
    Validates the caller is authenticated and in the allowed list.
    Raises PermissionError if not.
    """
    caller = get_caller_identity(ctx)
    if not caller:
        raise PermissionError("Invalid or missing service token")
    if caller not in allowed:
        raise PermissionError(
            f"Agent '{caller}' is not authorised for this tool. "
            f"Allowed: {allowed}"
        )
    return caller


def require_tool_caller(ctx: Context | None, tool_name: str) -> str:
    """
    Validates the caller is authenticated and allowed to invoke the named MCP tool.
    This is the server-side capability boundary for agent/tool access.
    """
    allowed = TOOL_POLICY.get(tool_name)
    if allowed is None:
        raise PermissionError(f"No MCP tool policy configured for '{tool_name}'")
    return require_caller(ctx, allowed=sorted(allowed))
