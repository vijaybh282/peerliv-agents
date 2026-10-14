from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.embeddings import embed_documents, embed_query
from app.prototypes.semantic_posts.cache import (
    QUERY_EMBEDDING_CACHE,
    SEMANTIC_SEARCH_CACHE,
    sha256_hex,
)
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult
from app.prototypes.semantic_posts.qdrant_store import (
    QDRANT_PAYLOAD_FIELDS,
    delete_posts,
    ensure_collection,
    get_embedding_content_hashes,
    search_posts,
    upsert_posts,
)
from app.prototypes.semantic_posts.internal_api import fetch_visible_post_ids
from app.prototypes.semantic_posts.llm_rerank import llm_rerank
from app.prototypes.semantic_posts.text import build_post_embedding_text, normalize_text
from app.services.search_topic_map import (
    DetectedSearchTopic,
    ResultTopicEvaluation,
    detect_search_topic,
    evaluate_result,
    evaluate_search_quality,
)

logger = logging.getLogger(__name__)

DELETE_EVENTS = {"PostDeleted", "PostModerationStatusChanged"}
UPSERT_EVENTS = {"PostPublished", "PostUpdated", "PostModerationStatusChanged"}
SEMANTIC_CACHE_VERSION = "v1"
QUERY_EMBEDDING_TTL_SECONDS = 24 * 60 * 60
SEMANTIC_SEARCH_TTL_SECONDS = 10 * 60


@dataclass(frozen=True)
class SemanticSearchDiagnostics:
    search_mode: str = "qdrant_semantic"
    embedding_ms: int = 0
    embedding_cache_hit: bool | None = None
    embedding_cache_lookup_ms: int = 0
    embedding_provider_ms: int = 0
    qdrant_search_ms: int = 0
    qdrant_result_mapping_ms: int = 0
    qdrant_limit: int = 0
    qdrant_payload_fields: tuple[str, ...] = ()
    sql_hydration_ms: int = 0
    sql_hydration_skipped: bool = True
    sql_hydration_reason: str = "qdrant_payload_sufficient"
    result_count: int = 0
    cache_hit: bool = False
    cache_lookup_ms: int = 0
    cache_key_version: str = SEMANTIC_CACHE_VERSION
    fallback_used: bool = False
    fallback_reason: str | None = None
    excluded_post_ids: tuple[str, ...] = ()
    excluded_result_count: int = 0
    quality_label: str = "not_evaluated"
    detected_topic: str | None = None
    primary_community: str | None = None
    secondary_topics: tuple[str, ...] = ()
    expected_terms: tuple[str, ...] = ()
    matched_terms: tuple[str, ...] = ()
    unmatched_expected_terms: tuple[str, ...] = ()
    quality_score: int = 0
    quality_reason: str = ""
    result_evaluations: tuple[dict[str, Any], ...] = ()
    error_type: str | None = None
    query_vector_size: int | None = None
    min_score: float = 0.0
    below_threshold_count: int = 0
    stale_removed_count: int = 0
    visibility_check: str = "disabled"

    def to_dict(self) -> dict[str, Any]:
        return {
            "searchMode": self.search_mode,
            "embeddingMs": self.embedding_ms,
            "embeddingCacheHit": self.embedding_cache_hit,
            "embeddingCacheLookupMs": self.embedding_cache_lookup_ms,
            "embeddingProviderMs": self.embedding_provider_ms,
            "qdrantSearchMs": self.qdrant_search_ms,
            "qdrantResultMappingMs": self.qdrant_result_mapping_ms,
            "qdrantLimit": self.qdrant_limit,
            "qdrantPayloadFields": list(self.qdrant_payload_fields),
            "sqlHydrationMs": self.sql_hydration_ms,
            "sqlHydrationSkipped": self.sql_hydration_skipped,
            "sqlHydrationReason": self.sql_hydration_reason,
            "resultCount": self.result_count,
            "cacheHit": self.cache_hit,
            "cacheLookupMs": self.cache_lookup_ms,
            "cacheKeyVersion": self.cache_key_version,
            "fallbackUsed": self.fallback_used,
            "fallbackReason": self.fallback_reason,
            "excludedPostIds": list(self.excluded_post_ids),
            "excludedResultCount": self.excluded_result_count,
            "qualityLabel": self.quality_label,
            "detectedTopic": self.detected_topic,
            "primaryCommunity": self.primary_community,
            "secondaryTopics": list(self.secondary_topics),
            "expectedTerms": list(self.expected_terms),
            "matchedTerms": list(self.matched_terms),
            "unmatchedExpectedTerms": list(self.unmatched_expected_terms),
            "qualityScore": self.quality_score,
            "qualityReason": self.quality_reason,
            "resultEvaluations": list(self.result_evaluations),
            "errorType": self.error_type,
            "queryVectorSize": self.query_vector_size,
            "minScore": self.min_score,
            "belowThresholdCount": self.below_threshold_count,
            "staleRemovedCount": self.stale_removed_count,
            "visibilityCheck": self.visibility_check,
        }


@dataclass(frozen=True)
class SemanticSearchResponse:
    items: list[SemanticPostResult]
    diagnostics: SemanticSearchDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "diagnostics": self.diagnostics.to_dict(),
        }


class SemanticSearchError(RuntimeError):
    def __init__(self, message: str, diagnostics: SemanticSearchDiagnostics) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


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

    searchable_posts = [post for post in posts if post.is_searchable]
    if not searchable_posts:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "skipped": len(posts),
            "vectorSize": 0,
        }

    texts = [build_post_embedding_text(post) for post in searchable_posts]
    fingerprint_prefix = "|".join(
        (
            "semantic-post-v2",
            settings.azure_openai_embedding_deployment,
            settings.azure_openai_embedding_model,
            settings.azure_openai_embedding_dimensions,
        )
    )
    hashes = [sha256_hex(f"{fingerprint_prefix}|{text}") for text in texts]

    existing_hashes = (
        {}
        if recreate_collection
        else get_embedding_content_hashes(
            [post.post_id for post in searchable_posts],
            collection_name=collection_name,
        )
    )
    changed = [
        (post, text, content_hash)
        for post, text, content_hash in zip(searchable_posts, texts, hashes)
        if existing_hashes.get(post.post_id) != content_hash
    ]
    unchanged = len(searchable_posts) - len(changed)
    if not changed:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "skipped": len(posts),
            "unchanged": unchanged,
            "vectorSize": 0,
        }

    changed_posts = [item[0] for item in changed]
    changed_texts = [item[1] for item in changed]
    changed_hashes = [item[2] for item in changed]
    vectors = embed_documents(changed_texts)

    if not vectors:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "skipped": len(posts) - len(changed_posts),
            "unchanged": unchanged,
            "vectorSize": 0,
        }

    vector_size = len(vectors[0])
    ensure_collection(
        vector_size=vector_size,
        collection_name=collection_name,
        recreate=recreate_collection,
    )
    indexed = upsert_posts(
        changed_posts,
        vectors,
        embedding_content_hashes=changed_hashes,
        collection_name=collection_name,
    )

    return {
        "collection": collection_name or settings.qdrant_posts_collection,
        "indexed": indexed,
        "skipped": len(posts) - len(changed_posts),
        "unchanged": unchanged,
        "vectorSize": vector_size,
    }


def sync_post_event(
    event_type: str,
    *,
    post: IndexablePost | None = None,
    post_id: str | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    if event_type not in UPSERT_EVENTS and event_type not in DELETE_EVENTS:
        raise ValueError(f"Unsupported post sync event: {event_type}")

    target_post_id = post_id or (post.post_id if post else None)
    if not target_post_id:
        raise ValueError("post_id or post is required for post sync events.")

    if event_type in DELETE_EVENTS and (post is None or not post.is_searchable):
        deleted = delete_posts([target_post_id], collection_name=collection_name)
        return {
            "eventType": event_type,
            "postId": target_post_id,
            "action": "deleted",
            "deleted": deleted,
            "collection": collection_name or settings.qdrant_posts_collection,
        }

    if post is None:
        raise ValueError("post is required for upsertable post sync events.")

    result = index_posts([post], collection_name=collection_name)
    return {
        "eventType": event_type,
        "postId": target_post_id,
        "action": "upserted" if result["indexed"] else "skipped",
        **result,
    }


def semantic_search_posts(
    *,
    query: str,
    top_k: int,
    community_id: str | None = None,
    collection_name: str | None = None,
    exclude_post_ids: list[str] | None = None,
) -> list[SemanticPostResult]:
    return semantic_search_posts_with_diagnostics(
        query=query,
        top_k=top_k,
        community_id=community_id,
        collection_name=collection_name,
        exclude_post_ids=exclude_post_ids,
    ).items


def semantic_search_posts_with_diagnostics(
    *,
    query: str,
    top_k: int,
    community_id: str | None = None,
    collection_name: str | None = None,
    exclude_post_ids: list[str] | None = None,
) -> SemanticSearchResponse:
    clean_query = normalize_text(query)
    excluded_ids = _normalize_excluded_post_ids(exclude_post_ids)
    if not clean_query:
        return SemanticSearchResponse(
            items=[],
            diagnostics=SemanticSearchDiagnostics(),
        )

    cache_started_at = time.perf_counter()
    result_cache_key = _semantic_search_cache_key(clean_query, community_id, top_k, excluded_ids)
    cached_response = SEMANTIC_SEARCH_CACHE.get(result_cache_key)
    cache_lookup_ms = round((time.perf_counter() - cache_started_at) * 1000)
    if cached_response is not None:
        cached_items, cached_diagnostics = cached_response
        return SemanticSearchResponse(
            items=list(cached_items),
            diagnostics=replace(
                cached_diagnostics,
                cache_hit=True,
                cache_lookup_ms=cache_lookup_ms,
                embedding_cache_hit=False,
                embedding_ms=0,
                embedding_cache_lookup_ms=0,
                embedding_provider_ms=0,
                qdrant_search_ms=0,
                qdrant_result_mapping_ms=0,
                fallback_used=False,
                fallback_reason=None,
            ),
        )

    embedding_cache_started_at = time.perf_counter()
    embedding_cache_key = _query_embedding_cache_key(clean_query)
    cached_vector = QUERY_EMBEDDING_CACHE.get(embedding_cache_key)
    embedding_cache_lookup_ms = round((time.perf_counter() - embedding_cache_started_at) * 1000)

    embedding_provider_started_at = time.perf_counter()
    embedding_cache_hit = cached_vector is not None
    if cached_vector is None:
        query_vector = embed_query(clean_query)
        embedding_provider_ms = round((time.perf_counter() - embedding_provider_started_at) * 1000)
        QUERY_EMBEDDING_CACHE.set(
            embedding_cache_key,
            tuple(query_vector),
            ttl_seconds=QUERY_EMBEDDING_TTL_SECONDS,
        )
    else:
        query_vector = list(cached_vector)
        embedding_provider_ms = 0
    embedding_ms = embedding_cache_lookup_ms + embedding_provider_ms

    qdrant_started_at = time.perf_counter()
    try:
        search_top_k = max(top_k * (5 if community_id is None else 3), top_k)
        raw_results = search_posts(
            query_vector=query_vector,
            top_k=search_top_k,
            community_id=community_id,
            collection_name=collection_name,
        )
        qdrant_search_ms = round((time.perf_counter() - qdrant_started_at) * 1000)
    except Exception as exc:
        qdrant_search_ms = round((time.perf_counter() - qdrant_started_at) * 1000)
        raise SemanticSearchError(
            "qdrant_semantic_search_failed",
            SemanticSearchDiagnostics(
                embedding_ms=embedding_ms,
                embedding_cache_hit=embedding_cache_hit,
                embedding_cache_lookup_ms=embedding_cache_lookup_ms,
                embedding_provider_ms=embedding_provider_ms,
                qdrant_search_ms=qdrant_search_ms,
                qdrant_result_mapping_ms=0,
                qdrant_limit=top_k,
                qdrant_payload_fields=tuple(QDRANT_PAYLOAD_FIELDS),
                sql_hydration_ms=0,
                sql_hydration_skipped=True,
                sql_hydration_reason="qdrant_payload_sufficient",
                result_count=0,
                cache_hit=False,
                cache_lookup_ms=cache_lookup_ms,
                cache_key_version=SEMANTIC_CACHE_VERSION,
                fallback_used=False,
                fallback_reason=_failure_reason(exc),
                excluded_post_ids=excluded_ids,
                excluded_result_count=0,
                quality_label="no_result",
                error_type=type(exc).__name__,
                query_vector_size=len(query_vector),
            ),
        ) from exc
    mapping_started_at = time.perf_counter()
    detected_topic = detect_search_topic(clean_query)
    min_score = settings.semantic_min_score
    relevant_results, below_threshold_count = _apply_relevance_floor(raw_results, min_score)
    ranked_results = _rerank_and_validate(relevant_results, clean_query, community_id, detected_topic)
    excluded_set = set(excluded_ids)
    available_results = [
        result for result in ranked_results if result.post_id not in excluded_set
    ]
    excluded_result_count = len(ranked_results) - len(available_results)
    if settings.semantic_dedupe_results:
        available_results = _drop_duplicate_results(available_results)
    stale_removed_count = 0
    visibility_check = "disabled"
    if settings.semantic_validate_posts and available_results:
        available_results, stale_removed_count, visibility_check = _drop_stale_posts(available_results)
    if settings.semantic_llm_rerank_enabled:
        available_results = llm_rerank(
            clean_query, available_results, max_candidates=settings.semantic_llm_rerank_candidates
        )
    results = available_results[:top_k]
    qdrant_result_mapping_ms = round((time.perf_counter() - mapping_started_at) * 1000)
    quality = evaluate_search_quality(clean_query, results)
    quality_reason = quality.qualityReason
    if not results and below_threshold_count:
        quality_reason = (
            f"All {below_threshold_count} candidates scored below the relevance floor "
            f"of {min_score:.2f}."
        )
    diagnostics = SemanticSearchDiagnostics(
        embedding_ms=embedding_ms,
        embedding_cache_hit=embedding_cache_hit,
        embedding_cache_lookup_ms=embedding_cache_lookup_ms,
        embedding_provider_ms=embedding_provider_ms,
        qdrant_search_ms=qdrant_search_ms,
        qdrant_result_mapping_ms=qdrant_result_mapping_ms,
        qdrant_limit=top_k,
        qdrant_payload_fields=tuple(QDRANT_PAYLOAD_FIELDS),
        sql_hydration_ms=0,
        sql_hydration_skipped=True,
        sql_hydration_reason="qdrant_payload_sufficient",
        result_count=len(results),
        cache_hit=False,
        cache_lookup_ms=cache_lookup_ms,
        cache_key_version=SEMANTIC_CACHE_VERSION,
        fallback_used=False,
        fallback_reason=None,
        excluded_post_ids=excluded_ids,
        excluded_result_count=excluded_result_count,
        quality_label=quality.qualityLabel,
        detected_topic=quality.detectedTopic.primaryTopic if quality.detectedTopic else None,
        primary_community=quality.detectedTopic.primaryHint.canonicalCommunity
        if quality.detectedTopic
        else None,
        secondary_topics=quality.detectedTopic.secondaryTopics if quality.detectedTopic else (),
        expected_terms=quality.detectedTopic.expectedTerms if quality.detectedTopic else (),
        matched_terms=tuple(quality.matchedTerms),
        unmatched_expected_terms=tuple(quality.unmatchedExpectedTerms),
        quality_score=quality.qualityScore,
        quality_reason=quality_reason,
        result_evaluations=tuple(item.to_dict() for item in quality.resultEvaluations),
        query_vector_size=len(query_vector),
        min_score=min_score,
        below_threshold_count=below_threshold_count,
        stale_removed_count=stale_removed_count,
        visibility_check=visibility_check,
    )
    SEMANTIC_SEARCH_CACHE.set(
        result_cache_key,
        (tuple(results), diagnostics),
        ttl_seconds=SEMANTIC_SEARCH_TTL_SECONDS,
    )

    return SemanticSearchResponse(
        items=results,
        diagnostics=diagnostics,
    )


def _failure_reason(exc: Exception) -> str:
    message = str(exc).strip()
    if message:
        return message[:300]
    return type(exc).__name__


def _embedding_model_key() -> str:
    deployment = (settings.azure_openai_embedding_deployment or "").strip()
    model = (settings.azure_openai_embedding_model or "").strip()
    return f"{deployment or 'embedding'}:{model or 'model'}"


def _query_embedding_cache_key(query: str) -> str:
    return f"embedding:v1:{_embedding_model_key()}:{sha256_hex(query)}"


def _semantic_search_cache_key(
    normalized_query: str,
    community_id: str | None,
    top_k: int,
    exclude_post_ids: tuple[str, ...] = (),
) -> str:
    community_key = community_id or "all"
    excluded_key = sha256_hex("|".join(exclude_post_ids)) if exclude_post_ids else "none"
    return (
        f"peer-search:v1:qdrant_semantic:{_embedding_model_key()}:"
        f"{sha256_hex(normalized_query)}:{community_key}:{top_k}:{excluded_key}:{SEMANTIC_CACHE_VERSION}"
    )


def _normalize_excluded_post_ids(values: list[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        post_id = str(value or "").strip()
        if not post_id or post_id in seen:
            continue
        seen.add(post_id)
        normalized.append(post_id)
    return tuple(normalized)


def _apply_relevance_floor(
    results: Sequence[SemanticPostResult],
    min_score: float,
) -> tuple[list[SemanticPostResult], int]:
    """Drop candidates whose cosine similarity is below ``min_score``.

    Returns the kept results and how many were dropped. A non-positive floor
    disables the gate.
    """
    if min_score <= 0:
        return list(results), 0
    kept = [result for result in results if result.score >= min_score]
    return kept, len(results) - len(kept)


def _rerank_and_validate(
    results: Sequence[SemanticPostResult],
    query: str,
    community_id: str | None,
    detected_topic: DetectedSearchTopic | None,
) -> list[SemanticPostResult]:
    weight = settings.semantic_topic_rerank_weight

    def relevance(result: SemanticPostResult) -> tuple[float, float, int]:
        evaluation = evaluate_result(result, detected_topic)
        community_filter_boost = 2 if community_id and result.community_id == community_id else 0
        return (
            result.score + weight * (evaluation.relevanceScore + community_filter_boost),
            result.score,
            len(evaluation.matchedTerms),
        )

    ranked = sorted(results, key=relevance, reverse=True)
    return [_with_peer_match_metadata(result, detected_topic) for result in ranked]


def _drop_stale_posts(
    results: Sequence[SemanticPostResult],
) -> tuple[list[SemanticPostResult], int, str]:
    """Remove posts the PeerLiv API no longer shows to members.

    Returns the kept results, how many were removed, and how the check went: ``ok`` or
    ``unavailable`` (the API could not be asked, so nothing was removed).
    """
    visible = fetch_visible_post_ids([result.post_id for result in results])
    if visible is None:
        logger.warning("post_visibility_check_unavailable candidates=%d", len(results))
        return list(results), 0, "unavailable"
    kept = [result for result in results if result.post_id in visible]
    return kept, len(results) - len(kept), "ok"


def _text_signature(value: str | None, length: int) -> str:
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"<[^>]+>", " ", value or "").lower()).strip()[:length]


def _drop_duplicate_results(results: Sequence[SemanticPostResult]) -> list[SemanticPostResult]:
    """Keep the best-ranked copy of each post.

    Two results are the same post when they share a normalised title or the same opening text,
    which catches reposts and copies whose title was edited. Results are expected in rank order,
    so the first copy seen is the best one.
    """
    seen_titles: set[str] = set()
    seen_openings: set[str] = set()
    kept: list[SemanticPostResult] = []
    for result in results:
        title = _text_signature(result.title, 200)
        opening = _text_signature(result.excerpt, 150)
        if (title and title in seen_titles) or (opening and opening in seen_openings):
            continue
        if title:
            seen_titles.add(title)
        if opening:
            seen_openings.add(opening)
        kept.append(result)
    return kept


def _with_peer_match_metadata(
    result: SemanticPostResult,
    detected_topic: DetectedSearchTopic | None,
) -> SemanticPostResult:
    evaluation = evaluate_result(result, detected_topic)
    matched_display = ", ".join(evaluation.matchedTerms[:5]) if evaluation.matchedTerms else "semantic similarity"
    return replace(
        result,
        source_type="peer_post",
        trust_level="peer_experience",
        category="peer_post",
        allowed_answer_behavior="peer_support_only",
        rerank_score=round(evaluation.relevanceScore + result.score, 4),
        matched_terms=evaluation.matchedTerms,
        matched_strong_terms=evaluation.matchedStrongTerms,
        matched_related_terms=evaluation.matchedRelatedTerms,
        negative_matches=evaluation.negativeMatches,
        community_match_type=evaluation.communityMatchType,
        relevance_score=evaluation.relevanceScore,
        relevance_label=evaluation.label,
        relevance_reason=evaluation.reason,
        why_matched=f"Matched terms: {matched_display}. {evaluation.reason}".strip(),
    )
