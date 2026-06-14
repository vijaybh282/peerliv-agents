from __future__ import annotations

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
    search_posts,
    upsert_posts,
)
from app.prototypes.semantic_posts.text import build_post_embedding_text, normalize_text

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
    quality_label: str = "not_evaluated"
    matched_terms: tuple[str, ...] = ()
    unmatched_expected_terms: tuple[str, ...] = ()
    error_type: str | None = None
    query_vector_size: int | None = None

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
            "qualityLabel": self.quality_label,
            "matchedTerms": list(self.matched_terms),
            "unmatchedExpectedTerms": list(self.unmatched_expected_terms),
            "errorType": self.error_type,
            "queryVectorSize": self.query_vector_size,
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
    vectors = embed_documents(texts)

    if not vectors:
        return {
            "collection": collection_name or settings.qdrant_posts_collection,
            "indexed": 0,
            "skipped": len(posts) - len(searchable_posts),
            "vectorSize": 0,
        }

    vector_size = len(vectors[0])
    ensure_collection(
        vector_size=vector_size,
        collection_name=collection_name,
        recreate=recreate_collection,
    )
    indexed = upsert_posts(searchable_posts, vectors, collection_name=collection_name)

    return {
        "collection": collection_name or settings.qdrant_posts_collection,
        "indexed": indexed,
        "skipped": len(posts) - len(searchable_posts),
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
) -> list[SemanticPostResult]:
    return semantic_search_posts_with_diagnostics(
        query=query,
        top_k=top_k,
        community_id=community_id,
        collection_name=collection_name,
    ).items


def semantic_search_posts_with_diagnostics(
    *,
    query: str,
    top_k: int,
    community_id: str | None = None,
    collection_name: str | None = None,
) -> SemanticSearchResponse:
    clean_query = normalize_text(query)
    if not clean_query:
        return SemanticSearchResponse(
            items=[],
            diagnostics=SemanticSearchDiagnostics(),
        )

    cache_started_at = time.perf_counter()
    result_cache_key = _semantic_search_cache_key(clean_query, community_id, top_k)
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
                quality_label="no_result",
                error_type=type(exc).__name__,
                query_vector_size=len(query_vector),
            ),
        ) from exc
    mapping_started_at = time.perf_counter()
    ranked_results = _rerank_and_validate(raw_results, clean_query, community_id)
    results = ranked_results[:top_k]
    qdrant_result_mapping_ms = round((time.perf_counter() - mapping_started_at) * 1000)
    matched_terms, unmatched_terms = _term_coverage(results, clean_query)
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
        quality_label=_quality_label(results, matched_terms),
        matched_terms=tuple(matched_terms),
        unmatched_expected_terms=tuple(unmatched_terms),
        query_vector_size=len(query_vector),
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
) -> str:
    community_key = community_id or "all"
    return (
        f"semantic-search:v1:{_embedding_model_key()}:"
        f"{sha256_hex(normalized_query)}:{community_key}:{top_k}:{SEMANTIC_CACHE_VERSION}"
    )


def _rerank_and_validate(
    results: Sequence[SemanticPostResult],
    query: str,
    community_id: str | None,
) -> list[SemanticPostResult]:
    normalized_query = normalize_text(query).lower()
    terms = [term for term in normalized_query.split() if len(term) >= 3]

    exact_query_phrases = [phrase for phrase in {normalized_query} if len(phrase) >= 4]
    phrase_aliases = {
        "hair fall": ["hair loss", "hair shedding", "scalp", "dandruff", "alopecia"],
        "acne": ["acne", "skincare", "skin", "pimples", "breakouts", "dermatologist"],
        "sleep": ["sleep", "insomnia", "fatigue", "rest"],
        "thyroid": ["thyroid", "hypothyroidism", "hashimoto", "tsh", "brain fog", "fatigue"],
    }
    for term in list(terms):
        for alias in phrase_aliases.get(term, []):
            if alias not in exact_query_phrases:
                exact_query_phrases.append(alias)

    def relevance(result: SemanticPostResult) -> tuple[int, float, int]:
        searchable = normalize_text(
            " ".join([result.title, result.excerpt, " ".join(result.tags)])
        ).lower()
        community = normalize_text(
            f"{result.community_id} {result.community_name}"
        ).lower()
        matched_terms = sum(1 for term in terms if term in searchable or term in community)
        title_tag_boost = sum(
            1
            for term in terms
            if term in normalize_text(f"{result.title} {' '.join(result.tags)}").lower()
        )
        exact_phrase_boost = sum(
            2
            for phrase in exact_query_phrases
            if phrase in searchable or phrase in community
        )
        community_score = 2 if community_id and result.community_id == community_id else 0
        community_penalty = -2 if community_id and result.community_id != community_id else 0
        recency_boost = 0
        created_at = normalize_text(result.created_at)
        if created_at:
            recency_boost = 1
        score = matched_terms * 3 + title_tag_boost * 2 + exact_phrase_boost + community_score + community_penalty + recency_boost
        return (score, result.score, matched_terms)

    return sorted(results, key=relevance, reverse=True)


def _expected_terms(query: str) -> list[str]:
    normalized = normalize_text(query).lower()
    terms = [term for term in normalized.split() if len(term) >= 3]
    expansions = {
        "hair": ["hair fall", "hair loss", "scalp", "dandruff", "alopecia", "minoxidil", "dermatologist"],
        "fall": ["hair fall", "hair loss", "scalp", "dandruff", "alopecia", "minoxidil", "dermatologist"],
        "acne": ["acne", "skincare", "skin", "pimples", "breakouts", "dermatologist"],
        "sleep": ["sleep", "insomnia", "tired", "fatigue", "rest"],
    }
    for term in list(terms):
        for expansion in expansions.get(term, []):
            if expansion not in terms:
                terms.append(expansion)
    return terms


def _term_coverage(
    results: Sequence[SemanticPostResult],
    query: str,
) -> tuple[list[str], list[str]]:
    expected = _expected_terms(query)
    haystack = normalize_text(
        " ".join(
            " ".join([item.title, item.excerpt, item.community_name, " ".join(item.tags)])
            for item in results
        )
    ).lower()
    matched = [term for term in expected if term in haystack]
    unmatched = [term for term in expected if term not in haystack]
    return matched, unmatched


def _quality_label(
    results: Sequence[SemanticPostResult],
    matched_terms: Sequence[str],
) -> str:
    if not results:
        return "no_result"
    if len(matched_terms) >= 2:
        return "good_result"
    if not matched_terms:
        return "false_positive"
    if (results[0].score if results else 0) < 0.35:
        return "weak_result"
    return "good_result"
