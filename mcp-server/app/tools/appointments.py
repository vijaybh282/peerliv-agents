import httpx
import logging
from app.fastmcp_compat import Context
from app.config import settings
from app.auth import require_tool_caller
from app.services.langsmith_tracing import (
    safe_trace_fields,
    summarize_collection_output,
    traceable,
)
from app.tool_errors import ErrorCode, code_for_upstream_failure, tool_error

logger = logging.getLogger(__name__)

_HTTP_CLIENT: httpx.AsyncClient | None = None

# What the appointment context endpoint means by these statuses (InternalAppointmentsController).
_STATUS_CODES = {404: ErrorCode.NOT_FOUND, 403: ErrorCode.CONSENT_REQUIRED}

_ERROR_MESSAGES = {
    ErrorCode.NOT_FOUND: "No appointment has this ID.",
    ErrorCode.CONSENT_REQUIRED: "The member has not consented to AI processing of this appointment.",
    ErrorCode.UPSTREAM_AUTH_FAILED: "This server could not authenticate to the PeerLiv API.",
    ErrorCode.UPSTREAM_TIMEOUT: "The PeerLiv API did not answer in time.",
    ErrorCode.UPSTREAM_UNAVAILABLE: "The PeerLiv API is unavailable.",
    ErrorCode.UPSTREAM_ERROR: "The PeerLiv API returned an unexpected response.",
    ErrorCode.INTERNAL_ERROR: "The tool failed unexpectedly.",
}


def _internal_headers() -> dict:
    return {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }


def _http_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=4.0, verify=settings.internal_api_verify_ssl, follow_redirects=True
        )
    return _HTTP_CLIENT


@traceable(
    name="mcp:get_appointment_context",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(appointment_id=inputs.get("appointment_id")),
    process_outputs=summarize_collection_output,
)
async def get_appointment_context(
    appointment_id: int,
    ctx: Context = None,
) -> dict:
    """
    Fetch an appointment's condition, doctor specialty, prep items, and prior
    visit notes for the Appointment Companion agent flow.
    RESTRICTED: health-nav-agent only. Read-only — never writes appointment data.

    Failures are tool errors whose text is JSON:
    {"error": {"code": ..., "message": ..., "retryable": ...}}. Codes: CALLER_NOT_ALLOWED,
    INVALID_ARGUMENT, NOT_FOUND, CONSENT_REQUIRED, UPSTREAM_AUTH_FAILED, UPSTREAM_TIMEOUT,
    UPSTREAM_UNAVAILABLE, UPSTREAM_ERROR, INTERNAL_ERROR.

    Args:
        appointment_id: The appointment's numeric ID
    """
    try:
        caller = require_tool_caller(ctx, "get_appointment_context")
    except PermissionError as exc:
        logger.warning("get_appointment_context refused: %s", exc)
        raise tool_error(ErrorCode.CALLER_NOT_ALLOWED, "This caller may not use this tool.") from None
    logger.info("get_appointment_context caller=%s appointment_id=%s", caller, appointment_id)

    if appointment_id <= 0:
        raise tool_error(ErrorCode.INVALID_ARGUMENT, "appointment_id must be a positive integer.")

    url = f"{settings.peerliv_api_base}/api/internal/appointments/{appointment_id}/context"
    try:
        response = await _http_client().get(url, headers=_internal_headers())
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
    except Exception as exc:
        code = code_for_upstream_failure(exc, _STATUS_CODES)
        logger.warning(
            "get_appointment_context failed appointment_id=%s code=%s error_type=%s",
            appointment_id,
            code.value,
            type(exc).__name__,
        )
        raise tool_error(code, _ERROR_MESSAGES[code]) from None
    return data
