from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.embeddings import embed_documents, embed_query
from app.prototypes.semantic_posts.text import normalize_text
from app.prototypes.trusted_knowledge.models import (
    CATEGORY_BEHAVIOR,
    TrustedKnowledgeChunk,
    TrustedKnowledgeResult,
)
from app.prototypes.trusted_knowledge.qdrant_store import (
    QDRANT_TRUSTED_PAYLOAD_FIELDS,
    ensure_collection,
    search_chunks,
    upsert_chunks,
)
from app.prototypes.trusted_knowledge.text import build_trusted_embedding_text
from app.services.red_flags import find_red_flag, is_crisis
from shared.communities import find_mentioned_community

# Re-ranking adds small boosts to cosine similarity (0 to 1), so a clearly closer article is not
# outranked by one that merely shares words or a category with the question. These were once
# whole points per matched word, which made cosine nearly irrelevant.
_TERM_BOOST = 0.01
_TITLE_TERM_BOOST = 0.02
_TERM_MATCH_CAP = 5
_CONDITION_BOOST = 0.08
_CATEGORY_BOOST = 0.05
_SAFETY_CATEGORY_BOOST = 0.15
_SAFETY_CATEGORIES = frozenset({"red_flags", "crisis_resource"})


@dataclass(frozen=True)
class TrustedKnowledgeDiagnostics:
    collection: str = settings.qdrant_trusted_knowledge_collection
    embedding_ms: int = 0
    qdrant_ms: int = 0
    candidate_count: int = 0
    final_count: int = 0
    stale_or_expired_count: int = 0
    below_threshold_count: int = 0
    min_score: float = 0.0
    rejected_count: int = 0
    rejection_reasons: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    qdrant_payload_fields: tuple[str, ...] = tuple(QDRANT_TRUSTED_PAYLOAD_FIELDS)
    error_type: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection": self.collection,
            "embeddingMs": self.embedding_ms,
            "qdrantMs": self.qdrant_ms,
            "candidateCount": self.candidate_count,
            "finalCount": self.final_count,
            "staleOrExpiredCount": self.stale_or_expired_count,
            "belowThresholdCount": self.below_threshold_count,
            "minScore": self.min_score,
            "rejectedCount": self.rejected_count,
            "rejectionReasons": list(self.rejection_reasons),
            "categories": list(self.categories),
            "qdrantPayloadFields": list(self.qdrant_payload_fields),
            "errorType": self.error_type,
            "fallbackReason": self.fallback_reason,
        }


@dataclass(frozen=True)
class TrustedKnowledgeSearchResponse:
    items: list[TrustedKnowledgeResult]
    diagnostics: TrustedKnowledgeDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "diagnostics": self.diagnostics.to_dict(),
        }


class TrustedKnowledgeValidationError(ValueError):
    def __init__(self, rejected: dict[str, list[str]]) -> None:
        super().__init__("trusted_knowledge_validation_failed")
        self.rejected = rejected


def index_trusted_chunks(
    chunks: Sequence[TrustedKnowledgeChunk],
    *,
    recreate_collection: bool = False,
    collection_name: str | None = None,
    skip_invalid: bool = False,
) -> dict[str, Any]:
    """Index approved chunks.

    By default a single invalid chunk rejects the whole call, which is right for an explicit
    request that names its chunks. A bulk rebuild passes ``skip_invalid=True`` so one bad chunk is
    quarantined (left out of the index and reported in ``rejected``) instead of blocking every
    other chunk from being indexed.
    """
    rejected = validate_trusted_chunks(chunks)
    if rejected and not skip_invalid:
        raise TrustedKnowledgeValidationError(rejected)

    indexable_chunks = [chunk for chunk in chunks if not chunk.validation_errors]
    if not indexable_chunks:
        return {
            "collection": collection_name or settings.qdrant_trusted_knowledge_collection,
            "indexed": 0,
            "skipped": len(chunks),
            "vectorSize": 0,
            "rejected": rejected,
        }

    vectors = embed_documents([build_trusted_embedding_text(chunk) for chunk in indexable_chunks])
    if not vectors:
        return {
            "collection": collection_name or settings.qdrant_trusted_knowledge_collection,
            "indexed": 0,
            "skipped": len(chunks),
            "vectorSize": 0,
            "rejected": rejected,
        }

    vector_size = len(vectors[0])
    ensure_collection(
        vector_size=vector_size,
        collection_name=collection_name,
        recreate=recreate_collection,
    )
    indexed = upsert_chunks(indexable_chunks, vectors, collection_name=collection_name)
    return {
        "collection": collection_name or settings.qdrant_trusted_knowledge_collection,
        "indexed": indexed,
        "skipped": len(chunks) - indexed,
        "vectorSize": vector_size,
        "rejected": rejected,
    }


def validate_trusted_chunks(
    chunks: Sequence[TrustedKnowledgeChunk],
) -> dict[str, list[str]]:
    rejected: dict[str, list[str]] = {}
    for chunk in chunks:
        errors = chunk.validation_errors
        if errors:
            rejected[chunk.knowledge_id or "<missing>"] = errors
    return rejected


def trusted_search_with_diagnostics(
    *,
    query: str,
    top_k: int | None = None,
    candidate_top_k: int | None = None,
    categories: Sequence[str] | None = None,
    collection_name: str | None = None,
) -> TrustedKnowledgeSearchResponse:
    clean_query = normalize_text(query)
    final_top_k = top_k or effective_trusted_top_k()
    candidates_k = candidate_top_k or settings.rag_trusted_knowledge_candidate_top_k
    # Categories inferred from the wording only nudge the ranking. A hard filter on a guess hides
    # the right article whenever the wording does not match, so only categories the caller named
    # explicitly restrict the search.
    required_categories = tuple(categories or ())
    selected_categories = required_categories or tuple(infer_trusted_categories(clean_query))
    if not clean_query or not settings.rag_trusted_knowledge_enabled:
        return TrustedKnowledgeSearchResponse(
            items=[],
            diagnostics=TrustedKnowledgeDiagnostics(
                collection=collection_name or settings.qdrant_trusted_knowledge_collection,
                categories=selected_categories,
            ),
        )

    embedding_started_at = time.perf_counter()
    try:
        query_vector = embed_query(clean_query)
    except Exception as exc:
        # An embedding outage must be reported as "unavailable" in diagnostics, not
        # raised through the chat workflow or mistaken for "no approved article".
        return TrustedKnowledgeSearchResponse(
            items=[],
            diagnostics=TrustedKnowledgeDiagnostics(
                collection=collection_name or settings.qdrant_trusted_knowledge_collection,
                embedding_ms=round((time.perf_counter() - embedding_started_at) * 1000),
                categories=selected_categories,
                error_type=type(exc).__name__,
                fallback_reason=str(exc)[:300],
            ),
        )
    embedding_ms = round((time.perf_counter() - embedding_started_at) * 1000)

    qdrant_started_at = time.perf_counter()
    try:
        candidates = search_chunks(
            query_vector=query_vector,
            top_k=max(candidates_k, final_top_k),
            categories=required_categories,
            collection_name=collection_name,
        )
        qdrant_ms = round((time.perf_counter() - qdrant_started_at) * 1000)
    except Exception as exc:
        qdrant_ms = round((time.perf_counter() - qdrant_started_at) * 1000)
        if _is_missing_collection(exc):
            # Nothing has been approved and indexed yet, so there is no collection. That is "no
            # approved article", not an outage, and it must not tell the member to try again.
            return TrustedKnowledgeSearchResponse(
                items=[],
                diagnostics=TrustedKnowledgeDiagnostics(
                    collection=collection_name or settings.qdrant_trusted_knowledge_collection,
                    embedding_ms=embedding_ms,
                    qdrant_ms=qdrant_ms,
                    categories=selected_categories,
                    fallback_reason="trusted_collection_missing",
                ),
            )
        return TrustedKnowledgeSearchResponse(
            items=[],
            diagnostics=TrustedKnowledgeDiagnostics(
                collection=collection_name or settings.qdrant_trusted_knowledge_collection,
                embedding_ms=embedding_ms,
                qdrant_ms=qdrant_ms,
                categories=selected_categories,
                error_type=type(exc).__name__,
                fallback_reason=str(exc)[:300],
            ),
        )

    # Qdrant always returns its nearest neighbours, so without a floor an unrelated question would
    # be answered with whichever approved article happens to be closest.
    floor = settings.rag_trusted_min_score
    relevant = [item for item in candidates if floor <= 0 or item.score >= floor]
    below_threshold = len(candidates) - len(relevant)
    stale_count = sum(1 for item in relevant if item.is_refresh_expired or item.deprecated_at_utc)
    usable = [
        item
        for item in relevant
        if item.review_status == "approved"
        and not item.deprecated_at_utc
        and (not settings.rag_trusted_enforce_refresh_date or not item.is_refresh_expired)
    ]
    ranked = _rerank_trusted_results(usable, clean_query, selected_categories)
    items = ranked[:final_top_k]
    return TrustedKnowledgeSearchResponse(
        items=items,
        diagnostics=TrustedKnowledgeDiagnostics(
            collection=collection_name or settings.qdrant_trusted_knowledge_collection,
            embedding_ms=embedding_ms,
            qdrant_ms=qdrant_ms,
            candidate_count=len(candidates),
            final_count=len(items),
            stale_or_expired_count=stale_count,
            below_threshold_count=below_threshold,
            min_score=floor,
            categories=selected_categories,
        ),
    )


def _is_missing_collection(exc: Exception) -> bool:
    """Qdrant answered 404: the collection does not exist."""
    return getattr(exc, "status_code", None) == 404


def infer_trusted_categories(query: str) -> list[str]:
    text = (query or "").lower()
    categories: list[str] = []
    if _is_red_flag_query(text):
        categories.append("red_flags")
    if re.search(r"\b(when|should i|see|visit|consult|doctor|endocrinologist|gynecologist|therapist|psychiatrist)\b", text):
        categories.append("when_to_see_doctor")
    if re.search(r"\b(what is|what does|mean|means|hba1c|tsh|t3|t4|ssri|insulin resistance|ovulation|panic attack)\b", text):
        categories.append("terminology")
        categories.append("condition_basic")
    if re.search(r"\b(questions? to ask|ask my doctor|ask the doctor|appointment questions)\b", text):
        categories.append("doctor_questions")
    if re.search(r"\b(track|log|before appointment|prepare|symptom diary|glucose logs|cycle pattern|triggers)\b", text):
        categories.append("appointment_tracking")
    if re.search(r"\b(sleep|food|stress|activity|lifestyle|fatigue|weight gain)\b", text):
        categories.append("lifestyle_context")
        categories.append("when_to_see_doctor")
    if re.search(r"\b(crisis|helpline|self harm|suicid|distress)\b", text):
        categories.append("crisis_resource")
        categories.append("red_flags")
    if not categories:
        categories.extend(["condition_basic", "terminology", "when_to_see_doctor"])
    return list(dict.fromkeys(category for category in categories if category in CATEGORY_BEHAVIOR))


def effective_trusted_top_k() -> int:
    return 2 if settings.rag_hard_budget_exceeded else settings.rag_trusted_knowledge_top_k


def effective_peer_top_k() -> int:
    return 3 if settings.rag_hard_budget_exceeded else settings.rag_peer_posts_top_k


def _rerank_trusted_results(
    results: Sequence[TrustedKnowledgeResult],
    query: str,
    categories: Sequence[str],
) -> list[TrustedKnowledgeResult]:
    normalized_query = normalize_text(query).lower()
    terms = [term for term in re.findall(r"[a-z0-9]+", normalized_query) if len(term) >= 3]
    query_condition = find_mentioned_community(normalized_query)

    def score(result: TrustedKnowledgeResult) -> tuple[float, float]:
        haystack = normalize_text(
            " ".join([result.title, result.condition, result.category, result.chunk_text])
        ).lower()
        matched_terms = tuple(term for term in terms if term in haystack)
        title_match = sum(1 for term in terms if term in normalize_text(result.title).lower())
        # The article is about the condition the question names (diabetes, thyroid, ...).
        condition_boost = (
            _CONDITION_BOOST
            if query_condition and find_mentioned_community(f"{result.condition} {result.title}") == query_condition
            else 0.0
        )
        category_boost = _CATEGORY_BOOST if result.category in categories else 0.0
        if result.category in _SAFETY_CATEGORIES and result.category in categories:
            category_boost = _SAFETY_CATEGORY_BOOST
        rerank = (
            result.score
            + min(len(matched_terms), _TERM_MATCH_CAP) * _TERM_BOOST
            + min(title_match, _TERM_MATCH_CAP) * _TITLE_TERM_BOOST
            + condition_boost
            + category_boost
        )
        return (rerank, result.score)

    ranked = sorted(results, key=score, reverse=True)
    return [_with_match_metadata(result, query, score(result)[0]) for result in ranked]


def _with_match_metadata(
    result: TrustedKnowledgeResult,
    query: str,
    rerank_score: float,
) -> TrustedKnowledgeResult:
    terms = [term for term in re.findall(r"[a-z0-9]+", normalize_text(query).lower()) if len(term) >= 3]
    haystack = normalize_text(
        " ".join([result.title, result.condition, result.category, result.chunk_text])
    ).lower()
    matched_terms = tuple(term for term in terms if term in haystack)
    matched_display = ", ".join(matched_terms[:5]) if matched_terms else "semantic similarity"
    source_note = "Source is approved educational content."
    if result.trust_level == "safety_routing":
        source_note = "Source is approved safety-routing content."
    return result.with_match_metadata(
        rerank_score=rerank_score,
        matched_terms=matched_terms,
        why_matched=f"Matched terms: {matched_display}. {source_note}",
    )


def _is_red_flag_query(text: str) -> bool:
    """Whether to also search the red-flag and crisis categories.

    This is broader than the safety gate on purpose: it only decides which categories are
    searched, so a bare "stroke" is a reason to look at red-flag content, not to route away.
    The term lists themselves are shared with the gate (app/services/red_flags.py).
    """
    return bool(
        find_red_flag(text)
        or is_crisis(text)
        or re.search(r"\bstroke\b", text, re.IGNORECASE)
    )
