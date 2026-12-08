import logging
from typing import Any

from app.config import settings
from shared.mcp_client import call_mcp_tool

logger = logging.getLogger(__name__)

APPOINTMENT_CONTEXT_TOOL_NAME = "get_appointment_context"


async def get_appointment_context(appointment_id: int) -> dict[str, Any]:
    """Fetch appointment condition/specialty/prep-items/prior-visit context via mcp-server.

    Returns an empty dict on any failure — appointment nodes degrade gracefully
    to working from the raw text/notes already in the request rather than failing
    the whole step when context enrichment is unavailable.
    """
    try:
        result = await call_mcp_tool(
            server_url=settings.mcp_server_url,
            service_token=settings.mcp_service_token,
            tool_name=APPOINTMENT_CONTEXT_TOOL_NAME,
            arguments={"appointment_id": appointment_id},
            verify_ssl=settings.mcp_verify_ssl,
        )
        return result if isinstance(result, dict) else {}
    except Exception as exc:
        logger.warning(
            "Appointment context fetch failed appointment_id=%s error=%s",
            appointment_id,
            exc,
        )
        return {}
