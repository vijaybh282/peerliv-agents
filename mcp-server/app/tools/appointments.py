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

logger = logging.getLogger(__name__)

_HTTP_CLIENT: httpx.AsyncClient | None = None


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

    Args:
        appointment_id: The appointment's numeric ID
    """
    caller = require_tool_caller(ctx, "get_appointment_context")
    logger.info("get_appointment_context caller=%s appointment_id=%s", caller, appointment_id)

    url = f"{settings.peerliv_api_base}/api/internal/appointments/{appointment_id}/context"
    response = await _http_client().get(url, headers=_internal_headers())
    response.raise_for_status()
    return response.json()
