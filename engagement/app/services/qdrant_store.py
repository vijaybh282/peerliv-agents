from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

from app.config import settings


def _qdrant_imports():
    try:
        from qdrant_client import AsyncQdrantClient
        from qdrant_client.http import models
    except ImportError as exc:  # pragma: no cover - dependency failure is deployment-specific
        raise RuntimeError(
            "qdrant-client is required for engagement member matching."
        ) from exc
    return AsyncQdrantClient, models


@lru_cache(maxsize=2)
def create_client(*, indexing: bool = False):
    AsyncQdrantClient, _ = _qdrant_imports()
    timeout = (
        settings.qdrant_indexing_timeout_seconds
        if indexing
        else settings.qdrant_timeout_seconds
    )
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=timeout,
    )


async def ensure_member_profiles_collection(vector_size: int) -> None:
    client = create_client(indexing=True)
    _, models = _qdrant_imports()
    collection = settings.qdrant_member_profiles_collection

    if not await client.collection_exists(collection):
        try:
            await client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
        except Exception:
            # Another request may have created the collection concurrently.
            if not await client.collection_exists(collection):
                raise

    try:
        await client.create_payload_index(
            collection_name=collection,
            field_name="userId",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
    except Exception:
        # Creating an existing payload index is harmless.
        pass


async def upsert_member_profile(
    *,
    user_id: int,
    handle: str,
    recent_post_titles: Sequence[str],
    post_count: int,
    last_active_at: str,
    vector: Sequence[float],
) -> None:
    await ensure_member_profiles_collection(len(vector))
    client = create_client(indexing=True)
    _, models = _qdrant_imports()
    await client.upsert(
        collection_name=settings.qdrant_member_profiles_collection,
        wait=True,
        points=[
            models.PointStruct(
                id=user_id,
                vector=list(vector),
                payload={
                    "userId": user_id,
                    "handle": handle,
                    "recentPostTitles": list(recent_post_titles),
                    "postCount": post_count,
                    "lastActiveAt": last_active_at,
                },
            )
        ],
    )


async def search_member_profiles(
    *,
    query_vector: Sequence[float],
    excluded_user_id: int,
    limit: int,
    score_threshold: float,
) -> list[dict[str, Any]]:
    client = create_client()
    _, models = _qdrant_imports()
    collection = settings.qdrant_member_profiles_collection
    if not await client.collection_exists(collection):
        return []

    query_filter = models.Filter(
        must_not=[
            models.FieldCondition(
                key="userId",
                match=models.MatchValue(value=excluded_user_id),
            )
        ]
    )
    if hasattr(client, "query_points"):
        response = await client.query_points(
            collection_name=collection,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        points = response.points
    else:  # pragma: no cover - compatibility with older qdrant-client releases
        points = await client.search(
            collection_name=collection,
            query_vector=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )

    candidates: list[dict[str, Any]] = []
    for point in points:
        payload = point.payload or {}
        user_id = payload.get("userId", point.id)
        recent_titles = payload.get("recentPostTitles") or []
        if isinstance(recent_titles, str):
            recent_titles = [title.strip() for title in recent_titles.split("|") if title.strip()]
        candidates.append(
            {
                "user_id": int(user_id),
                "handle": str(payload.get("handle") or "member"),
                "relevance_score": float(point.score),
                "recent_post_titles": [str(title) for title in recent_titles],
            }
        )
    return candidates
