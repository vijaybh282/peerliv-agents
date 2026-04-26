from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.config import settings
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult


def _qdrant_imports():
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models
    except ImportError as exc:
        raise RuntimeError(
            "qdrant-client is required for the semantic search prototype. "
            "Install src/ai-python/requirements.txt."
        ) from exc

    return QdrantClient, models


def _point_id(post_id: str) -> int | str:
    if post_id.isdigit():
        return int(post_id)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"peerliv-post:{post_id}"))


def create_client():
    QdrantClient, _ = _qdrant_imports()
    api_key = settings.qdrant_api_key or None
    return QdrantClient(url=settings.qdrant_url, api_key=api_key)


def ensure_collection(
    *,
    vector_size: int,
    collection_name: str | None = None,
    recreate: bool = False,
) -> None:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_client()
    _, models = _qdrant_imports()

    exists = client.collection_exists(collection)
    if exists and recreate:
        client.delete_collection(collection)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )


def upsert_posts(
    posts: Sequence[IndexablePost],
    vectors: Sequence[Sequence[float]],
    *,
    collection_name: str | None = None,
) -> int:
    if len(posts) != len(vectors):
        raise ValueError("posts and vectors must have the same length.")

    collection = collection_name or settings.qdrant_posts_collection
    client = create_client()
    _, models = _qdrant_imports()

    points = [
        models.PointStruct(
            id=_point_id(post.post_id),
            vector=list(vector),
            payload=post.payload,
        )
        for post, vector in zip(posts, vectors)
    ]

    if points:
        client.upsert(collection_name=collection, points=points)

    return len(points)


def search_posts(
    *,
    query_vector: Sequence[float],
    top_k: int,
    community_id: str | None = None,
    collection_name: str | None = None,
) -> list[SemanticPostResult]:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_client()
    _, models = _qdrant_imports()

    query_filter = None
    if community_id:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="communityId",
                    match=models.MatchValue(value=community_id),
                )
            ]
        )

    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=collection,
            query=list(query_vector),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        points = response.points
    else:
        points = client.search(
            collection_name=collection,
            query_vector=list(query_vector),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

    return [
        SemanticPostResult.from_qdrant(point.payload or {}, point.score)
        for point in points
    ]
