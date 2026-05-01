import asyncio

import httpx

from app.config import settings

try:
    from app.prototypes.semantic_posts.embeddings import embed_query
except ImportError:
    from app.services.embeddings import embed_query


async def fetch_member_recent_posts(user_id: int) -> list[dict]:
    url = f"{settings.peerliv_api_base}/api/internal/engagement/member/{user_id}/recent-posts"
    async with httpx.AsyncClient(timeout=8.0) as client:
        response = await client.get(
            url,
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        response.raise_for_status()
        return response.json()


async def upsert_member_profile(user_id: int, handle: str) -> None:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    posts = await fetch_member_recent_posts(user_id)
    if not posts:
        return

    profile_text = " ".join(
        f"{post['title']} {post['content'][:200]}"
        for post in posts
    )
    embedding = await asyncio.to_thread(embed_query, profile_text)

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )
    collection_name = getattr(settings, "qdrant_member_profiles_collection", "member_profiles")

    collections = [collection.name for collection in client.get_collections().collections]
    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=len(embedding), distance=Distance.COSINE),
        )

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=user_id,
                vector=embedding,
                payload={
                    "user_id": user_id,
                    "handle": handle,
                    "post_count": len(posts),
                },
            )
        ],
    )
