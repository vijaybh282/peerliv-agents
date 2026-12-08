from typing import Any

try:
    from fastmcp import Context, FastMCP
except ImportError:  # pragma: no cover - depends on installed FastMCP package layout
    from mcp.server.fastmcp import Context, FastMCP

try:
    from fastmcp.exceptions import ToolError
except ImportError:  # pragma: no cover - depends on installed FastMCP package layout
    from mcp.server.fastmcp.exceptions import ToolError


def get_http_headers(ctx: Context | None = None, include: set[str] | None = None) -> dict[str, str]:
    try:
        from fastmcp.server.dependencies import get_http_headers as _get_http_headers

        return _normalize_headers(_get_http_headers(include=include), include)
    except Exception:
        pass

    request = _get_context_request(ctx)
    if request is None or not hasattr(request, "headers"):
        return {}

    return _normalize_headers(dict(request.headers), include)


def build_mcp_app(mcp: FastMCP) -> Any:
    if hasattr(mcp, "http_app"):
        return mcp.http_app(transport="sse")

    if hasattr(mcp, "sse_app"):
        mcp.settings.sse_path = "/sse"
        mcp.settings.message_path = "/messages/"
        return mcp.sse_app()

    if hasattr(mcp, "streamable_http_app"):
        mcp.settings.streamable_http_path = "/"
        return mcp.streamable_http_app()

    raise RuntimeError("Unsupported FastMCP package: no HTTP app factory found")


def _get_context_request(ctx: Context | None) -> Any:
    if ctx is None:
        return None
    try:
        return ctx.request_context.request
    except Exception:
        return None


def _normalize_headers(
    headers: dict[str, str],
    include: set[str] | None,
) -> dict[str, str]:
    normalized = {str(key).lower(): str(value) for key, value in headers.items()}
    if include is None:
        return normalized
    wanted = {key.lower() for key in include}
    return {key: value for key, value in normalized.items() if key in wanted}
