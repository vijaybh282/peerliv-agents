import httpx

from app.config import settings
from app.services.search_indexer import index_member_profile


async def fetch_member_recent_posts(user_id: int) -> list[dict]:
    url = f"{settings.peerliv_api_base}/api/internal/engagement/member/{user_id}/recent-posts"
    async with httpx.AsyncClient(timeout=8.0, verify=settings.internal_api_verify_ssl) as client:
        response = await client.get(
            url,
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        response.raise_for_status()
        return response.json()


async def upsert_member_profile(user_id: int, handle: str) -> dict:
    posts = await fetch_member_recent_posts(user_id)
    return await index_member_profile(user_id, handle, posts)
