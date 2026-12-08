from __future__ import annotations

import json
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit


def _content_text(content: Any) -> str:
    text = getattr(content, "text", None)
    if text is not None:
        return str(text)
    if isinstance(content, Mapping):
        value = content.get("text")
        if value is not None:
            return str(value)
    return str(content)


def _coerce_tool_data(result: Any) -> Any:
    data = getattr(result, "data", None)
    if data is not None:
        data_result = getattr(data, "result", None)
        if data_result is not None:
            return data_result
        return data

    output_result = getattr(result, "result", None)
    if output_result is not None:
        return output_result

    structured = getattr(result, "structured_content", None)
    if structured is not None:
        if isinstance(structured, Mapping) and "result" in structured:
            return structured["result"]
        return structured

    content = getattr(result, "content", None) or []
    if len(content) == 1:
        text = _content_text(content[0])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    return [_content_text(item) for item in content]


def _sse_url(server_url: str) -> str:
    cleaned = server_url.rstrip("/")
    if cleaned.endswith("/sse"):
        return cleaned

    parsed = urlsplit(cleaned)
    path = f"{parsed.path}/sse" if parsed.path else "/sse"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


async def call_mcp_tool(
    *,
    server_url: str,
    service_token: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    timeout: float = 15.0,
    verify_ssl: bool = True,
) -> Any:
    """Call a PeerLiv MCP tool with the agent's service identity.

    The service token travels with the request, so the server's certificate is checked unless a
    caller turns that off (``MCP_VERIFY_SSL=false``, for a local self-signed certificate).
    """

    if not server_url:
        raise RuntimeError("MCP_SERVER_URL is required for MCP tool calls.")
    if not service_token:
        raise RuntimeError("MCP_SERVICE_TOKEN is required for MCP tool calls.")

    from fastmcp import Client
    from fastmcp.client.transports import SSETransport

    transport = SSETransport(
        _sse_url(server_url),
        headers={"x-service-token": service_token},
        verify=verify_ssl,
    )
    client = Client(transport, timeout=timeout)
    async with client:
        result = await client.call_tool(
            tool_name,
            arguments or {},
            timeout=timeout,
        )
    return _coerce_tool_data(result)
