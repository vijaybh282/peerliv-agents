from __future__ import annotations

from collections.abc import Sequence

from app.config import settings
from app.prototypes.semantic_posts.embeddings import embed_documents, embed_query
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult
from app.prototypes.semantic_posts.qdrant_store import (
    ensure_collection,
    search_posts,
    upsert_posts,
)
from app.prototypes.semantic_posts.text import build_post_embedding_text, normalize_text


def index_posts(
    posts: Sequence[IndexablePost],
    *,
    recreate_collection: bool = False,
    collection_name: str | None = None,
) -> dict:
    if not posts:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "vectorSize": 0,
        }

    texts = [build_post_embedding_text(post) for post in posts]
    vectors = embed_documents(texts)

    if not vectors:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "vectorSize": 0,
        }

    vector_size = len(vectors[0])
    ensure_collection(
        vector_size=vector_size,
        collection_name=collection_name,
        recreate=recreate_collection,
    )
    indexed = upsert_posts(posts, vectors, collection_name=collection_name)

    return {
        "collection": collection_name or settings.qdrant_posts_collection,
        "indexed": indexed,
        "vectorSize": vector_size,
    }


def semantic_search_posts(
    *,
    query: str,
    top_k: int,
    community_id: str | None = None,
    collection_name: str | None = None,
) -> list[SemanticPostResult]:
    clean_query = normalize_text(query)
    if not clean_query:
        return []

    query_vector = embed_query(clean_query)
    return search_posts(
        query_vector=query_vector,
        top_k=top_k,
        community_id=community_id,
        collection_name=collection_name,
    )
