from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.config import settings

router = APIRouter(prefix="/v1/experimental/posts", tags=["semantic-posts-prototype"])


class SemanticPostSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    community_id: str | None = Field(default=None, max_length=100)


class SemanticPostSearchResponse(BaseModel):
    items: list[dict]


class IndexPostsRequest(BaseModel):
    community_id: str | None = Field(default=None, max_length=100)
    batch_size: int = Field(default=500, ge=1, le=500)


class IndexPostsResponse(BaseModel):
    total_indexed: int
    batches: int
    collection: str


def _validate_service_token(token: str | None) -> None:
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


@router.post("/search-semantic")
async def search_semantic_posts(
    request: SemanticPostSearchRequest,
    x_service_token: str | None = Header(default=None),
) -> SemanticPostSearchResponse:
    _validate_service_token(x_service_token)

    from app.prototypes.semantic_posts.service import semantic_search_posts

    results = await asyncio.to_thread(
        semantic_search_posts,
        query=request.query,
        top_k=request.top_k,
        community_id=request.community_id,
    )

    return SemanticPostSearchResponse(items=[item.to_dict() for item in results])


@router.post("/index-all")
async def index_all_posts(
    request: IndexPostsRequest,
    x_service_token: str | None = Header(default=None),
) -> IndexPostsResponse:
    _validate_service_token(x_service_token)

    from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
    from app.prototypes.semantic_posts.service import index_posts

    total_indexed = 0
    batches = 0
    offset = 0
    collection: str | None = None

    while True:
        posts = await fetch_indexable_posts(
            limit=request.batch_size,
            offset=offset,
            community_id=request.community_id,
        )
        if not posts:
            break

        result = await asyncio.to_thread(
            index_posts,
            posts,
            recreate_collection=(batches == 0 and request.community_id is None),
        )
        collection = result["collection"]
        total_indexed += int(result["indexed"])
        batches += 1
        offset += len(posts)

        if len(posts) < request.batch_size:
            break

    return IndexPostsResponse(
        total_indexed=total_indexed,
        batches=batches,
        collection=collection or settings.qdrant_posts_collection,
    )
