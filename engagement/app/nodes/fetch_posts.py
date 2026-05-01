import httpx

from app.config import settings
from app.schemas.state import UnansweredPost


async def fetch_unanswered_posts(state) -> dict:
    url = f"{settings.peerliv_api_base}/api/internal/engagement/unanswered"
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(
            url,
            params={"hoursOld": 48, "limit": 20},
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        response.raise_for_status()

    return {
        "unanswered_posts": [
            UnansweredPost(**post)
            for post in response.json()
        ]
    }
