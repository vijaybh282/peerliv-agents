from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.services.search_indexer import index_posts


async def backfill() -> None:
    async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
        response = await client.get(
            f"{settings.peerliv_api_base}/api/internal/ai/posts/index-candidates",
            headers={"x-service-token": settings.peerliv_internal_api_token},
            params={"limit": 500},
        )
        response.raise_for_status()
        posts = response.json()

    print(f"Backfilling {len(posts)} posts...")
    for index in range(0, len(posts), 50):
        batch = posts[index:index + 50]
        await index_posts(batch)
        print(f"Indexed {min(index + 50, len(posts))}/{len(posts)}")


if __name__ == "__main__":
    asyncio.run(backfill())
