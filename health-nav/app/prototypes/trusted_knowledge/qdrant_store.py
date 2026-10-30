from __future__ import annotations

import uuid
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.qdrant_store import (
    _extract_vector_size,
    _qdrant_imports,
    create_client,
    create_indexing_client,
)
from app.prototypes.trusted_knowledge.models import (
    TrustedKnowledgeChunk,
    TrustedKnowledgeResult,
)


QDRANT_TRUSTED_PAYLOAD_FIELDS = [
    "sourceType",
    "trustLevel",
    "allowedAnswerBehavior",
    "knowledgeId",
    "condition",
    "category",
    "title",
    "chunkText",
    "sourceName",
    "sourceUrl",
    "sourcePublishedAtUtc",
    "reviewStatus",
    "reviewedAtUtc",
    "refreshDueAtUtc",
    "deprecatedAtUtc",
    "sourceLicenseNotes",
    "createdAtUtc",
    "updatedAtUtc",
]


def _point_id(knowledge_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"peerliv-trusted-knowledge:{knowledge_id}"))


@lru_cache(maxsize=16)
def get_collection_vector_size(collection_name: str | None = None) -> int | None:
    collection = collection_name or settings.qdrant_trusted_knowledge_collection
    client = create_client()
    info = client.get_collection(collection)
    vectors_config = getattr(getattr(info, "config", None), "params", None)
    vectors_config = getattr(vectors_config, "vectors", None)
    return _extract_vector_size(vectors_config)


def clear_collection_metadata_caches() -> None:
    """Forget cached vector sizes and index setup after a collection is (re)created."""
    get_collection_vector_size.cache_clear()
    ensure_search_payload_indexes.cache_clear()


def ensure_collection(
    *,
    vector_size: int,
    collection_name: str | None = None,
    recreate: bool = False,
) -> None:
    collection = collection_name or settings.qdrant_trusted_knowledge_collection
    client = create_indexing_client()
    _, models = _qdrant_imports()

    exists = client.collection_exists(collection)
    if exists and recreate:
        client.delete_collection(collection)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
        clear_collection_metadata_caches()

    _ensure_payload_indexes(client, collection)


def _ensure_payload_indexes(client: Any, collection: str) -> None:
    _, models = _qdrant_imports()
    payload_schema = getattr(models, "PayloadSchemaType", None)
    keyword_schema = getattr(payload_schema, "KEYWORD", "keyword")
    datetime_schema = getattr(payload_schema, "DATETIME", "datetime")

    index_specs = (
        ("sourceType", keyword_schema),
        ("trustLevel", keyword_schema),
        ("allowedAnswerBehavior", keyword_schema),
        ("knowledgeId", keyword_schema),
        ("condition", keyword_schema),
        ("category", keyword_schema),
        ("reviewStatus", keyword_schema),
        ("reviewedAtUtc", datetime_schema),
        ("refreshDueAtUtc", datetime_schema),
        ("deprecatedAtUtc", datetime_schema),
    )

    for field_name, field_schema in index_specs:
        try:
            client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=field_schema,
            )
        except Exception:
            continue


@lru_cache(maxsize=16)
def ensure_search_payload_indexes(collection_name: str | None = None) -> None:
    collection = collection_name or settings.qdrant_trusted_knowledge_collection
    client = create_client()
    if not client.collection_exists(collection):
        return
    _ensure_payload_indexes(client, collection)


def upsert_chunks(
    chunks: Sequence[TrustedKnowledgeChunk],
    vectors: Sequence[Sequence[float]],
    *,
    collection_name: str | None = None,
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length.")

    collection = collection_name or settings.qdrant_trusted_knowledge_collection
    client = create_indexing_client()
    _, models = _qdrant_imports()
    points = [
        models.PointStruct(id=_point_id(chunk.knowledge_id), vector=list(vector), payload=chunk.payload)
        for chunk, vector in zip(chunks, vectors)
    ]
    if points:
        client.upsert(collection_name=collection, points=points)
    return len(points)


def search_chunks(
    *,
    query_vector: Sequence[float],
    top_k: int,
    categories: Sequence[str] | None = None,
    collection_name: str | None = None,
) -> list[TrustedKnowledgeResult]:
    collection = collection_name or settings.qdrant_trusted_knowledge_collection
    client = create_client()
    _, models = _qdrant_imports()
    query_vector_values = list(query_vector)

    ensure_search_payload_indexes(collection)
    collection_vector_size = get_collection_vector_size(collection)
    if collection_vector_size and len(query_vector_values) != collection_vector_size:
        raise ValueError(
            "qdrant_vector_size_mismatch "
            f"collection={collection} expected={collection_vector_size} "
            f"actual={len(query_vector_values)}"
        )

    must: list[Any] = [
        models.FieldCondition(key="reviewStatus", match=models.MatchValue(value="approved")),
    ]
    if categories:
        must.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="category", match=models.MatchValue(value=category))
                    for category in categories
                ]
            )
        )
    query_filter = models.Filter(must=must)

    if hasattr(client, "search"):
        points = client.search(
            collection_name=collection,
            query_vector=query_vector_values,
            query_filter=query_filter,
            limit=top_k,
            with_payload=QDRANT_TRUSTED_PAYLOAD_FIELDS,
        )
    else:
        response = client.query_points(
            collection_name=collection,
            query=query_vector_values,
            query_filter=query_filter,
            limit=top_k,
            with_payload=QDRANT_TRUSTED_PAYLOAD_FIELDS,
        )
        points = response.points

    return [
        TrustedKnowledgeResult.from_qdrant(point.payload or {}, point.score)
        for point in points
    ]
