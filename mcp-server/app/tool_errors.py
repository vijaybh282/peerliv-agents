"""Structured errors for MCP tools.

A failure is still raised as an MCP tool error, so a caller's exception handling keeps working.
The error text is one JSON object the caller can branch on:

    {"error": {"code": "NOT_FOUND", "message": "...", "retryable": false}}

Codes are part of the tool's contract: add new ones, but do not rename or reuse them. Messages are
fixed strings, so internal URLs, tokens, upstream bodies and exception text never reach the caller.
"""

import json
from enum import Enum

import httpx

from app.fastmcp_compat import ToolError


class ErrorCode(str, Enum):
    CALLER_NOT_ALLOWED = "CALLER_NOT_ALLOWED"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    NOT_FOUND = "NOT_FOUND"
    CONSENT_REQUIRED = "CONSENT_REQUIRED"
    UPSTREAM_AUTH_FAILED = "UPSTREAM_AUTH_FAILED"
    UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
    UPSTREAM_UNAVAILABLE = "UPSTREAM_UNAVAILABLE"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# Only these are worth trying again without changing anything.
_RETRYABLE = {ErrorCode.UPSTREAM_TIMEOUT, ErrorCode.UPSTREAM_UNAVAILABLE}


def tool_error(code: ErrorCode, message: str) -> ToolError:
    body = {"code": code.value, "message": message, "retryable": code in _RETRYABLE}
    return ToolError(json.dumps({"error": body}))


def code_for_upstream_failure(exc: Exception, status_codes: dict[int, ErrorCode] | None = None) -> ErrorCode:
    """Classify a failed call to a backend API.

    ``status_codes`` says what a status means for one endpoint, such as 403 for missing consent.
    """
    if isinstance(exc, httpx.TimeoutException):
        return ErrorCode.UPSTREAM_TIMEOUT
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status_codes and status in status_codes:
            return status_codes[status]
        if status == 401:
            return ErrorCode.UPSTREAM_AUTH_FAILED
        if status == 429 or status >= 500:
            return ErrorCode.UPSTREAM_UNAVAILABLE
        return ErrorCode.UPSTREAM_ERROR
    if isinstance(exc, httpx.TransportError):
        return ErrorCode.UPSTREAM_UNAVAILABLE
    if isinstance(exc, (httpx.RequestError, ValueError)):  # ValueError: the body was not JSON
        return ErrorCode.UPSTREAM_ERROR
    return ErrorCode.INTERNAL_ERROR
