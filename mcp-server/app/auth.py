from app.config import settings
from fastmcp import Context
from fastmcp.server.dependencies import get_http_headers

_TOKEN_MAP: dict[str, str] = {}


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
    token = get_http_headers(include={"x-service-token"}).get("x-service-token", "")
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
