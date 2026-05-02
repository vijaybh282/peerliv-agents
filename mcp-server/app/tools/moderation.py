import httpx
import logging
from fastmcp import Context
from app.config import settings
from app.auth import require_caller

logger = logging.getLogger(__name__)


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
    require_caller(ctx, allowed=["moderation-agent"])

    url = f"{settings.peerliv_api_base}/api/internal/moderation/author/{user_id}"
    async with httpx.AsyncClient(timeout=8.0, verify=False) as client:
        r = await client.get(
            url,
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        r.raise_for_status()
        return r.json()
