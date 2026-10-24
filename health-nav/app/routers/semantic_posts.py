from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.prototypes.semantic_posts.models import IndexablePost
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeChunk
from shared.service_auth import check_service_token

router = APIRouter(prefix="/v1/experimental/posts", tags=["semantic-posts-prototype"])


class SemanticPostSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    community_id: str | None = Field(default=None, max_length=100)


class SemanticPostSearchResponse(BaseModel):
    items: list[dict]
    diagnostics: dict = Field(default_factory=dict)


class IndexPostsRequest(BaseModel):
    community_id: str | None = Field(default=None, max_length=100)
    batch_size: int = Field(default=500, ge=1, le=500)


class IndexPostsResponse(BaseModel):
    total_indexed: int
    batches: int
    collection: str


class IndexTrustedKnowledgeAllResponse(IndexPostsResponse):
    # Chunks left out of the index because they fail the indexer's rules, with the reasons.
    rejected: dict[str, list[str]] = Field(default_factory=dict)


class PostSyncResponse(BaseModel):
    visible_posts: int = Field(alias="visiblePosts")
    indexed: int
    unchanged: int
    removed: int
    removal_skipped: str | None = Field(default=None, alias="removalSkipped")
    duration_ms: int = Field(alias="durationMs")

    model_config = {"populate_by_name": True}


class ReconcilePostsRequest(BaseModel):
    delete: bool = False


class ReconcilePostsResponse(BaseModel):
    collection: str
    indexed: int
    orphaned: int
    orphan_sample: list[str] = Field(alias="orphanSample")
    deleted: int
    dry_run: bool = Field(alias="dryRun")

    model_config = {"populate_by_name": True}


class SyncPostEventRequest(BaseModel):
    event_type: str = Field(alias="eventType")
    post_id: str | None = Field(default=None, alias="postId")
    post: dict | None = None


class SyncPostEventResponse(BaseModel):
    event_type: str = Field(alias="eventType")
    post_id: str = Field(alias="postId")
    action: str
    collection: str
    indexed: int | None = None
    deleted: int | None = None
    skipped: int | None = None


class TrustedKnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    candidate_top_k: int = Field(default=20, ge=1, le=30)
    categories: list[str] | None = None


class TrustedKnowledgeIndexRequest(BaseModel):
    chunks: list[dict] = Field(default_factory=list)
    recreate_collection: bool = Field(default=False, alias="recreateCollection")


class TrustedKnowledgeIndexResponse(BaseModel):
    collection: str
    indexed: int
    skipped: int
    vector_size: int = Field(alias="vectorSize")


class IndexTrustedKnowledgeRequest(BaseModel):
    batch_size: int = Field(default=500, ge=1, le=500)


def _validate_service_token(token: str | None, *, require_configured: bool = False) -> None:
    # Endpoints that can recreate or bulk-rewrite a collection set require_configured,
    # so they stay locked even in an environment that allows unauthenticated calls.
    check_service_token(
        token,
        expected=settings.service_token,
        app_env=settings.app_env,
        require_configured=require_configured,
    )


@router.post("/search-semantic")
async def search_semantic_posts(
    request: SemanticPostSearchRequest,
    x_service_token: str | None = Header(default=None),
) -> SemanticPostSearchResponse:
    _validate_service_token(x_service_token)

    from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics

    response = await asyncio.to_thread(
        semantic_search_posts_with_diagnostics,
        query=request.query,
        top_k=request.top_k,
        community_id=request.community_id,
    )

    return SemanticPostSearchResponse(**response.to_dict())


@router.post("/index-all")
async def index_all_posts(
    request: IndexPostsRequest,
    x_service_token: str | None = Header(default=None),
) -> IndexPostsResponse:
    _validate_service_token(x_service_token, require_configured=True)

    from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
    from app.prototypes.semantic_posts.rebuild import abandon_rebuild, finish_rebuild, new_versioned_name
    from app.prototypes.semantic_posts.service import index_posts

    base = settings.qdrant_posts_collection
    # A full rebuild (no community filter) writes to a new collection and swaps it in at the end,
    # so search never sees an empty or half-built index and a failed run changes nothing. A
    # community-scoped run only adds to the live index.
    full_rebuild = request.community_id is None
    target = new_versioned_name(base) if full_rebuild else base

    total_indexed = 0
    batches = 0
    after_post_id = 0

    try:
        while True:
            posts = await fetch_indexable_posts(
                limit=request.batch_size,
                community_id=request.community_id,
                after_post_id=after_post_id,
            )
            if not posts:
                break

            result = await asyncio.to_thread(
                index_posts,
                posts,
                recreate_collection=(full_rebuild and batches == 0),
                collection_name=target,
            )
            total_indexed += int(result["indexed"])
            batches += 1
            last_id = max(_numeric_post_id(post.post_id) for post in posts)

            if len(posts) < request.batch_size or last_id <= after_post_id:
                break
            after_post_id = last_id

        if full_rebuild:
            if total_indexed == 0:
                # Nothing to index (empty database, wrong environment): keep the live index.
                raise HTTPException(
                    status_code=409,
                    detail={"error": "rebuild_empty", "message": "No posts were indexed; the live index was left unchanged."},
                )
            await asyncio.to_thread(finish_rebuild, base, target)
    except BaseException:
        if full_rebuild:
            await asyncio.to_thread(abandon_rebuild, target)
        raise

    return IndexPostsResponse(
        total_indexed=total_indexed,
        batches=batches,
        collection=base if full_rebuild else target,
    )


def _numeric_post_id(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@router.get("/switches")
async def list_switches(
    x_service_token: str | None = Header(default=None),
) -> dict:
    """Every on/off switch with its live value on this revision, its default, and what turning it
    off does. Read-only: change a switch with the environment variable (see FEATURE_SWITCHES.md)."""
    _validate_service_token(x_service_token, require_configured=True)

    from app import feature_switches

    return {"switches": feature_switches.effective()}


@router.post("/sync")
async def sync_posts_now(
    x_service_token: str | None = Header(default=None),
) -> PostSyncResponse:
    """Run one sync pass now: index new and edited posts, remove ones no longer visible."""
    _validate_service_token(x_service_token, require_configured=True)

    from app.prototypes.semantic_posts.sync import sync_posts

    try:
        result = await sync_posts()
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail={"error": "post_sync_failed", "message": str(exc)}) from exc
    return PostSyncResponse(**result)


@router.post("/reconcile")
async def reconcile_posts(
    request: ReconcilePostsRequest,
    x_service_token: str | None = Header(default=None),
) -> ReconcilePostsResponse:
    """Remove index entries for posts that are no longer visible. Dry run unless ``delete`` is set."""
    _validate_service_token(x_service_token, require_configured=True)

    from app.prototypes.semantic_posts.reconcile import ReconcileError, reconcile_posts as run_reconcile

    try:
        result = await asyncio.to_thread(run_reconcile, delete=request.delete)
    except ReconcileError as exc:
        raise HTTPException(status_code=409, detail={"error": "reconcile_refused", "message": str(exc)}) from exc
    return ReconcilePostsResponse(**result)


@router.post("/sync-event")
async def sync_post_event(
    request: SyncPostEventRequest,
    x_service_token: str | None = Header(default=None),
) -> SyncPostEventResponse:
    _validate_service_token(x_service_token)

    from app.prototypes.semantic_posts.service import sync_post_event as sync_event

    post = IndexablePost.from_api(request.post) if request.post else None
    result = await asyncio.to_thread(
        sync_event,
        request.event_type,
        post=post,
        post_id=request.post_id,
    )

    return SyncPostEventResponse(
        eventType=result["eventType"],
        postId=str(result["postId"]),
        action=result["action"],
        collection=result["collection"],
        indexed=result.get("indexed"),
        deleted=result.get("deleted"),
        skipped=result.get("skipped"),
    )


@router.post("/trusted-knowledge/search")
async def search_trusted_knowledge(
    request: TrustedKnowledgeSearchRequest,
    x_service_token: str | None = Header(default=None),
) -> SemanticPostSearchResponse:
    _validate_service_token(x_service_token)

    from app.prototypes.trusted_knowledge.service import trusted_search_with_diagnostics

    response = await asyncio.to_thread(
        trusted_search_with_diagnostics,
        query=request.query,
        top_k=request.top_k,
        candidate_top_k=request.candidate_top_k,
        categories=request.categories,
    )
    return SemanticPostSearchResponse(**response.to_dict())


@router.post("/trusted-knowledge/index")
async def index_trusted_knowledge(
    request: TrustedKnowledgeIndexRequest,
    x_service_token: str | None = Header(default=None),
) -> TrustedKnowledgeIndexResponse:
    _validate_service_token(x_service_token, require_configured=True)

    from app.prototypes.trusted_knowledge.service import (
        TrustedKnowledgeValidationError,
        index_trusted_chunks,
    )

    chunks = [TrustedKnowledgeChunk.from_api(item) for item in request.chunks]
    try:
        result = await asyncio.to_thread(
            index_trusted_chunks,
            chunks,
            recreate_collection=request.recreate_collection,
        )
    except TrustedKnowledgeValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "trusted_knowledge_validation_failed", "rejected": exc.rejected},
        ) from exc

    return TrustedKnowledgeIndexResponse(
        collection=result["collection"],
        indexed=result["indexed"],
        skipped=result["skipped"],
        vectorSize=result["vectorSize"],
    )


@router.post("/trusted-knowledge/index-all")
async def index_all_trusted_knowledge(
    request: IndexTrustedKnowledgeRequest,
    x_service_token: str | None = Header(default=None),
) -> IndexTrustedKnowledgeAllResponse:
    _validate_service_token(x_service_token, require_configured=True)

    from app.prototypes.trusted_knowledge.internal_api import fetch_indexable_trusted_chunks
    from app.prototypes.trusted_knowledge.service import index_trusted_chunks

    total_indexed = 0
    batches = 0
    offset = 0
    collection: str | None = None
    recreated = False
    rejected: dict[str, list[str]] = {}

    while True:
        chunks = await fetch_indexable_trusted_chunks(limit=request.batch_size, offset=offset)
        if not chunks:
            break

        # A bad chunk is quarantined rather than failing the rebuild. The collection is recreated
        # with the first batch that has something to index, so a batch of only bad chunks cannot
        # leave the previous index in place.
        result = await asyncio.to_thread(
            index_trusted_chunks,
            chunks,
            recreate_collection=not recreated,
            skip_invalid=True,
        )
        collection = result["collection"]
        total_indexed += int(result["indexed"])
        rejected.update(result.get("rejected") or {})
        if result["vectorSize"]:
            recreated = True
        batches += 1
        offset += len(chunks)

        if len(chunks) < request.batch_size:
            break

    return IndexTrustedKnowledgeAllResponse(
        total_indexed=total_indexed,
        batches=batches,
        collection=collection or settings.qdrant_trusted_knowledge_collection,
        rejected=rejected,
    )
