from __future__ import annotations

import re
import uuid
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult


def _qdrant_imports():
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models
    except ImportError as exc:
        raise RuntimeError(
            "qdrant-client is required for the semantic search prototype. "
            "Install health-nav/requirements.txt."
        ) from exc

    return QdrantClient, models


def _point_id(post_id: str) -> int | str:
    if post_id.isdigit():
        return int(post_id)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"peerliv-post:{post_id}"))


@lru_cache(maxsize=4)
def create_client(timeout: float | None = None):
    """Shared Qdrant client. ``timeout`` defaults to the short interactive-search timeout."""
    QdrantClient, _ = _qdrant_imports()
    api_key = settings.qdrant_api_key or None
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=timeout if timeout is not None else settings.qdrant_timeout_seconds,
    )


def create_indexing_client():
    """Client for index writes, which need a longer timeout than a search."""
    return create_client(settings.qdrant_indexing_timeout_seconds)


def clear_collection_metadata_caches() -> None:
    """Forget cached vector sizes and index setup after a collection is (re)created.

    Without this, a collection recreated with a different embedding dimension keeps
    failing the vector-size check until the process restarts.
    """
    get_collection_vector_size.cache_clear()
    ensure_search_payload_indexes.cache_clear()


def _extract_vector_size(vectors_config: Any) -> int | None:
    if vectors_config is None:
        return None

    size = getattr(vectors_config, "size", None)
    if isinstance(size, int):
        return size

    if isinstance(vectors_config, dict):
        default_config = vectors_config.get("") or vectors_config.get("default")
        if default_config is not None:
            default_size = _extract_vector_size(default_config)
            if default_size is not None:
                return default_size

        first_config = next(iter(vectors_config.values()), None)
        return _extract_vector_size(first_config)

    if hasattr(vectors_config, "values"):
        first_config = next(iter(vectors_config.values()), None)
        return _extract_vector_size(first_config)

    return None


@lru_cache(maxsize=16)
def get_collection_vector_size(collection_name: str | None = None) -> int | None:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_client()
    info = client.get_collection(collection)
    vectors_config = getattr(getattr(info, "config", None), "params", None)
    vectors_config = getattr(vectors_config, "vectors", None)
    return _extract_vector_size(vectors_config)


def ensure_collection(
    *,
    vector_size: int,
    collection_name: str | None = None,
    recreate: bool = False,
) -> None:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_indexing_client()
    _, models = _qdrant_imports()

    exists = client.collection_exists(collection)
    if exists and recreate:
        # An alias cannot be deleted as a collection. Recreate what it points at, under that
        # collection's own name, so the alias stays valid.
        collection = resolve_alias(collection) or collection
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
        clear_collection_metadata_caches()

    _ensure_payload_indexes(client, collection)


def _ensure_payload_indexes(client: Any, collection: str) -> None:
    _, models = _qdrant_imports()
    payload_schema = getattr(models, "PayloadSchemaType", None)
    keyword_schema = getattr(payload_schema, "KEYWORD", "keyword")
    bool_schema = getattr(payload_schema, "BOOL", "bool")
    datetime_schema = getattr(payload_schema, "DATETIME", "datetime")

    index_specs = (
        ("sourceType", keyword_schema),
        ("trustLevel", keyword_schema),
        ("category", keyword_schema),
        ("allowedAnswerBehavior", keyword_schema),
        ("communityId", keyword_schema),
        ("status", keyword_schema),
        ("visibility", keyword_schema),
        ("moderationStatus", keyword_schema),
        ("isDeleted", bool_schema),
        ("createdAtUtc", datetime_schema),
    )

    for field_name, field_schema in index_specs:
        try:
            client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=field_schema,
            )
        except Exception:
            # Index creation is best effort for existing collections; the search path
            # still fails loudly if the filter cannot be applied.
            continue


@lru_cache(maxsize=16)
def ensure_search_payload_indexes(collection_name: str | None = None) -> None:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_client()
    if not client.collection_exists(collection):
        return

    _ensure_payload_indexes(client, collection)


def upsert_posts(
    posts: Sequence[IndexablePost],
    vectors: Sequence[Sequence[float]],
    *,
    embedding_content_hashes: Sequence[str] | None = None,
    collection_name: str | None = None,
) -> int:
    if len(posts) != len(vectors):
        raise ValueError("posts and vectors must have the same length.")

    collection = collection_name or settings.qdrant_posts_collection
    client = create_indexing_client()
    _, models = _qdrant_imports()

    hashes = list(embedding_content_hashes or [""] * len(posts))
    if len(hashes) != len(posts):
        raise ValueError("posts and embedding_content_hashes must have the same length.")

    points = [
        models.PointStruct(
            id=_point_id(post.post_id),
            vector=list(vector),
            payload={**post.payload, "embeddingContentHash": content_hash},
        )
        for post, vector, content_hash in zip(posts, vectors, hashes)
    ]

    if points:
        client.upsert(collection_name=collection, points=points)

    return len(points)


def get_embedding_content_hashes(
    post_ids: Sequence[str],
    *,
    collection_name: str | None = None,
) -> dict[str, str]:
    """Return stored embedding fingerprints without reading vectors."""
    collection = collection_name or settings.qdrant_posts_collection
    client = create_indexing_client()
    if not client.collection_exists(collection):
        return {}

    point_ids = [_point_id(str(post_id)) for post_id in post_ids if str(post_id).strip()]
    if not point_ids:
        return {}

    points = client.retrieve(
        collection_name=collection,
        ids=point_ids,
        with_payload=["postId", "embeddingContentHash"],
        with_vectors=False,
    )
    return {
        str((point.payload or {}).get("postId") or ""): str(
            (point.payload or {}).get("embeddingContentHash") or ""
        )
        for point in points
        if (point.payload or {}).get("postId")
    }


def resolve_alias(alias: str) -> str | None:
    """The collection an alias points at, or None if there is no such alias."""
    client = create_indexing_client()
    for item in client.get_aliases().aliases:
        if item.alias_name == alias:
            return item.collection_name
    return None


def swap_alias(alias: str, new_collection: str) -> dict[str, Any]:
    """Point ``alias`` at ``new_collection`` in one atomic step.

    Qdrant will not create an alias with the name of an existing collection. The first rebuild
    after moving to aliases therefore has to remove the old plain collection of that name first;
    that is a one-time gap of a moment, reported as ``replacedPlainCollection``.
    """
    client = create_indexing_client()
    _, models = _qdrant_imports()
    previous = resolve_alias(alias)
    replaced_plain = False

    if previous is None and client.collection_exists(alias):
        client.delete_collection(alias)
        replaced_plain = True

    operations = []
    if previous is not None:
        operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=new_collection, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)
    clear_collection_metadata_caches()
    return {"previous": previous, "replacedPlainCollection": replaced_plain}


def list_versioned_collections(base: str) -> list[str]:
    """Collections built by a rebuild of ``base``, oldest first (their names sort by timestamp)."""
    client = create_indexing_client()
    # Only names a rebuild produced (a 14-digit timestamp), so a collection someone created by
    # hand with a similar name is never mistaken for an old version and pruned.
    pattern = re.compile(rf"^{re.escape(base)}_v\d{{14}}$")
    return sorted(item.name for item in client.get_collections().collections if pattern.match(item.name))


def delete_collection(name: str) -> None:
    client = create_indexing_client()
    if client.collection_exists(name):
        client.delete_collection(name)


def iter_indexed_post_ids(
    *,
    collection_name: str | None = None,
    page_size: int = 256,
) -> Iterator[str]:
    """Every post id stored in the collection, read without vectors."""
    collection = collection_name or settings.qdrant_posts_collection
    client = create_indexing_client()
    if not client.collection_exists(collection):
        return

    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=page_size,
            offset=offset,
            with_payload=["postId"],
            with_vectors=False,
        )
        for point in points:
            post_id = str((point.payload or {}).get("postId") or "")
            if post_id:
                yield post_id
        if offset is None:
            break


def delete_posts(
    post_ids: Sequence[str],
    *,
    collection_name: str | None = None,
) -> int:
    collection = collection_name or settings.qdrant_posts_collection
    client = create_indexing_client()

    point_ids = [_point_id(str(post_id)) for post_id in post_ids if str(post_id).strip()]
    if point_ids:
        _, models = _qdrant_imports()
        client.delete(
            collection_name=collection,
            points_selector=models.PointIdsList(points=point_ids),
        )

    return len(point_ids)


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
    query_vector_values = list(query_vector)

    ensure_search_payload_indexes(collection)

    collection_vector_size = get_collection_vector_size(collection)
    if collection_vector_size and len(query_vector_values) != collection_vector_size:
        raise ValueError(
            "qdrant_vector_size_mismatch "
            f"collection={collection} expected={collection_vector_size} "
            f"actual={len(query_vector_values)}"
        )

    status_filter = models.Filter(
        should=[
            models.FieldCondition(
                key="status",
                match=models.MatchValue(value=value),
            )
            for value in ("published", "approved", "active", "Published", "Approved", "Active")
        ]
    )
    moderation_status_filter = models.Filter(
        should=[
            models.FieldCondition(
                key="moderationStatus",
                match=models.MatchValue(value=value),
            )
            for value in ("published", "approved", "Published", "Approved")
        ]
    )
    must = [
        status_filter,
        moderation_status_filter,
        models.FieldCondition(
            key="visibility",
            match=models.MatchValue(value="public"),
        ),
        models.FieldCondition(
            key="isDeleted",
            match=models.MatchValue(value=False),
        ),
    ]
    if community_id:
        must.append(
            models.FieldCondition(
                key="communityId",
                match=models.MatchValue(value=community_id),
            )
        )
    query_filter = models.Filter(must=must)

    if hasattr(client, "search"):
        points = client.search(
            collection_name=collection,
            query_vector=query_vector_values,
            query_filter=query_filter,
            limit=top_k,
            with_payload=QDRANT_PAYLOAD_FIELDS,
        )
    else:
        response = client.query_points(
            collection_name=collection,
            query=query_vector_values,
            query_filter=query_filter,
            limit=top_k,
            with_payload=QDRANT_PAYLOAD_FIELDS,
        )
        points = response.points

    return [
        SemanticPostResult.from_qdrant(point.payload or {}, point.score)
        for point in points
    ]


QDRANT_PAYLOAD_FIELDS = [
    "postId",
    "sourceType",
    "trustLevel",
    "category",
    "allowedAnswerBehavior",
    "title",
    "excerpt",
    "communityId",
    "communityName",
    "tags",
    "createdAtUtc",
    "status",
    "visibility",
]
