import httpx

from app.config import settings
from app.schemas.state import EngagementState


async def filter_candidates(state: EngagementState) -> dict:
    if not state.candidates:
        return {"filtered_candidates": []}

    filtered = []
    async with httpx.AsyncClient(timeout=5.0) as client:
        for candidate in state.candidates[:5]:
            url = (
                f"{settings.peerliv_api_base}"
                f"/api/internal/engagement/member/{candidate.user_id}/notification-cooldown"
            )
            response = await client.get(
                url,
                headers={"x-service-token": settings.peerliv_internal_api_token},
            )
            if response.status_code != 200:
                continue

            data = response.json()
            if data.get("notifiedWithinDays", 0) < 3:
                filtered.append(candidate)

    return {"filtered_candidates": filtered[:2]}
