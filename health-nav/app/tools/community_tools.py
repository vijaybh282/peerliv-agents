import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import settings
from app.services.langsmith_tracing import (
    safe_trace_fields,
    summarize_text_output,
    traceable,
)
from app.services.search_mode_policy import (
    SearchConfig,
    SearchMode,
    SearchModeDecision,
    choose_search_mode,
    normalize_search_query,
)
from shared.communities import KNOWN_COMMUNITY_SLUGS, canonical_slug
from shared.mcp_client import call_mcp_tool

logger = logging.getLogger(__name__)

# Legacy tool name. Peer search used to go through the MCP server and now runs in this
# process (see _run_semantic_post_search); only match_community still calls MCP. The
# "mcp:search_community_posts" label is kept because traces, dashboards and tests key on
# it. Trace metadata carries a `transport` field ("in_process" or "http") that says how
# the search really ran.
SEARCH_TOOL_NAME = "search_community_posts"
SEARCH_WARNING_THRESHOLD_MS = 1500
SEARCH_SLOW_THRESHOLD_MS = 2000
SEARCH_TIMEOUT_SECONDS = settings.search_posts_timeout_seconds
# Upper bound on the keyword fallback, so a failed vector search plus a slow fallback
# cannot double the user's wait.
SEARCH_FALLBACK_TIMEOUT_SECONDS = 8.0

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SEARCH_COMMAND_RE = re.compile(
    r"\b(?:can you|could you|please|pls|i want to|i need to|help me|"
    r"search|find|show|show me|look for|lookup|look up|get me|"
    r"discussions?|posts?|threads?|experiences?|stories?)\b",
    re.IGNORECASE,
)

_SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "around",
    "about",
    "for",
    "from",
    "in",
    "into",
    "is",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "related",
    "the",
    "to",
    "with",
}

_PHRASE_EXPANSIONS = {
    "acne skin": ["acne", "skin", "skincare", "pimples", "breakouts", "dermatologist"],
    "blood sugar": ["diabetes", "glucose", "hba1c", "sugar levels", "blood glucose"],
    "sugar level": ["diabetes", "glucose", "hba1c", "blood sugar", "sugar levels"],
    "sugar levels": ["diabetes", "glucose", "hba1c", "blood sugar", "blood glucose"],
    "hair fall": ["hair loss", "hair shedding", "scalp", "dandruff", "alopecia"],
    "hairfall": ["hair loss", "hair shedding", "scalp", "dandruff", "alopecia"],
    "brain fog": ["memory", "concentration", "thyroid", "fatigue"],
    "insulin resistance": ["pcos", "diabetes", "metformin", "blood sugar"],
    "sleep problems": ["sleep", "insomnia", "rest", "fatigue"],
}

_TOKEN_EXPANSIONS = {
    "acne": ["skin", "pimples", "breakouts", "skincare", "dermatologist"],
    "diet": ["food", "nutrition", "meal", "meals", "eating"],
    "diabetes": ["blood sugar", "glucose", "hba1c", "sugar", "blood glucose"],
    "fatigue": ["tired", "tiredness", "exhausted", "energy"],
    "hair": ["hair fall", "hair loss", "hair shedding", "scalp", "dandruff"],
    "pcos": ["polycystic", "hormones", "androgen", "insulin resistance"],
    "skin": ["acne", "skincare", "pimples", "breakouts", "dermatologist"],
    "skincare": ["acne", "skin", "pimples", "breakouts", "dermatologist"],
    "sleep": ["insomnia", "rest", "tired", "fatigue"],
    "sugar": ["diabetes", "glucose", "hba1c", "blood glucose"],
    "thyroid": ["hypothyroidism", "hyperthyroidism", "hashimoto", "tsh", "fatigue", "brain fog"],
    "tiredness": ["fatigue", "tired", "exhausted", "energy"],
    "tired": ["fatigue", "tiredness", "exhausted", "energy"],
}

@dataclass
class SearchPostsToolResult:
    text: str
    items: list[dict[str, Any]] = field(default_factory=list)
    timing: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    normalized_query: str = ""
    community_filter: str = ""
    status: str = "succeeded"

    def __str__(self) -> str:
        return self.text


async def _call_mcp(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    timeout: float = 15.0,
) -> Any:
    return await call_mcp_tool(
        server_url=settings.mcp_server_url,
        service_token=settings.mcp_service_token,
        tool_name=tool_name,
        arguments=arguments,
        timeout=timeout,
        verify_ssl=settings.mcp_verify_ssl,
    )


def normalize_community_id(community_id: Optional[str]) -> str:
    """The community slug to search, from an id or name.

    An id that is not in the known list is searched as given and returns nothing if no such
    community has posts. It is never swapped for another community: silently searching
    ``general`` instead hid the mistake and returned the wrong posts. An empty input still
    means ``general``, as before. Text with nothing usable in it returns an empty string,
    which means no community filter.
    """
    if not community_id:
        return "general"

    slug = canonical_slug(community_id)
    if slug and slug not in KNOWN_COMMUNITY_SLUGS:
        logger.info("Searching a community that is not in the known list community_id=%s", slug)
    return slug


def normalize_post_search_query(message: str) -> str:
    """Extract useful search terms from conversational search requests."""
    return normalize_search_query(message)


def _legacy_expand_post_search_query(message: str) -> str:
    """Expand conversational search terms for older benchmark utilities."""
    original = message or ""
    lowered = original.lower()
    cleaned = _SEARCH_COMMAND_RE.sub(" ", lowered).replace("-", " ")

    terms: list[str] = []
    seen: set[str] = set()

    def add_term(value: str) -> None:
        term = re.sub(r"\s+", " ", value.strip().lower())
        if len(term) < 2 or term in _SEARCH_STOPWORDS:
            return
        if term in seen:
            return
        seen.add(term)
        terms.append(term)

    for phrase, expansions in _PHRASE_EXPANSIONS.items():
        if phrase in lowered:
            add_term(phrase)
            for expansion in expansions:
                add_term(expansion)

    tokens = [
        token.lower()
        for token in _TOKEN_RE.findall(cleaned)
        if token.lower() not in _SEARCH_STOPWORDS and len(token) >= 2
    ]

    for token in tokens:
        add_term(token)
        for expansion in _TOKEN_EXPANSIONS.get(token, []):
            add_term(expansion)

    if not terms:
        return original.strip()

    return " ".join(terms[:12])


@traceable(
    name="mcp:match_community",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        trace_id=inputs.get("trace_id"),
        user_id=inputs.get("user_id"),
        message_length=len(inputs.get("message") or ""),
    ),
    process_outputs=lambda output: {"community_name": output},
)
async def match_community(
    message: str,
    trace_id: str | None = None,
    user_id: str | None = None,
) -> str:
    started_at = time.perf_counter()
    data = await _call_mcp("match_community", {"message": message})
    if isinstance(data, dict):
        community_name = data.get("communityName") or data.get("community_name")
    else:
        community_name = data

    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "MCP community match completed trace_id=%s user_id=%s community_name=%s latency_ms=%s",
        trace_id,
        user_id,
        community_name,
        latency_ms,
    )
    return str(community_name)


@traceable(
    name="mcp:search_community_posts",
    run_type="tool",
    process_inputs=lambda inputs: safe_trace_fields(
        trace_id=inputs.get("trace_id"),
        user_id=inputs.get("user_id"),
        query_length=len(inputs.get("query") or ""),
        community_id=inputs.get("community_id"),
    ),
    process_outputs=summarize_text_output,
)
async def search_posts(
    query: str,
    community_id: Optional[str],
    trace_id: str | None = None,
    user_id: str | None = None,
    exclude_post_ids: Optional[list[str]] = None,
    safety_metadata: Optional[dict[str, Any]] = None,
) -> SearchPostsToolResult:
    from app.prototypes.semantic_posts.service import SemanticSearchError

    # Routing normally sends red flags and crisis messages away before any search. Passing
    # the safety state through makes the search policy a second, independent line of defence.
    decision = choose_search_mode(
        query=query,
        intent="search_posts",
        safety_classification=safety_metadata or {},
        config=_search_config(),
    )
    normalized_query = decision.normalizedQuery
    excluded_ids = _normalize_post_ids(exclude_post_ids)
    # Cross-community search is the default only when no community is provided.
    # If a caller scopes the search, keep that boundary all the way through
    # semantic and keyword retrieval.
    normalized_community_id = normalize_community_id(community_id) if community_id else ""
    retrieval_community_id = normalized_community_id or None
    started_at = time.perf_counter()
    try:
        if decision.searchMode == SearchMode.NONE:
            items = []
            diagnostics = _search_mode_diagnostics(decision)
            if decision.queryType == "safety_route":
                status = "safety_route"
            elif decision.queryType == "switched_off":
                status = "disabled"
            else:
                status = "skipped"
        elif decision.searchMode == SearchMode.HYBRID:
            items, diagnostics, status = await _run_hybrid_post_search(
                normalized_query=normalized_query,
                community_id=retrieval_community_id,
                trace_id=trace_id,
                excluded_ids=excluded_ids,
                decision=decision,
            )
        else:
            items, diagnostics, status = await _run_semantic_post_search(
                normalized_query=normalized_query,
                community_id=retrieval_community_id,
                excluded_ids=excluded_ids,
                decision=decision,
            )
    except (asyncio.TimeoutError, TimeoutError):
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.warning(
            "MCP post search timed out trace_id=%s user_id=%s community_id=%s query_length=%s latency_ms=%s",
            trace_id,
            user_id,
            normalized_community_id,
            len(query or ""),
            latency_ms,
        )
        timeout_diagnostics = {
            "searchMode": decision.searchMode,
            "searchModeReason": decision.reason,
            "queryType": decision.queryType,
            "normalizedQuery": normalized_query,
            "policyVersion": decision.policyVersion,
            "hybridEnabled": decision.hybridEnabled,
            "semanticEnabled": decision.semanticEnabled,
            "excludedPostIds": excluded_ids,
            "excludedResultCount": 0,
            "fallbackUsed": False,
            "fallbackReason": "search_posts_timeout",
            "sqlHydrationMs": 0,
            "sqlHydrationSkipped": True,
            "sqlHydrationReason": "qdrant_payload_sufficient",
            "errorType": "TimeoutError",
        }
        fallback = await _run_keyword_fallback(
            normalized_query=normalized_query,
            community_id=retrieval_community_id,
            trace_id=trace_id,
            excluded_ids=excluded_ids,
            reason="search_posts_timeout",
        )
        if fallback is None:
            return SearchPostsToolResult(
                text=(
                    "Search is taking longer than expected right now. "
                    "Please try a broader phrase or run the search again."
                ),
                timing=_search_tool_timing(
                    duration_ms=latency_ms,
                    status="timeout",
                    result_count=0,
                    normalized_query=normalized_query,
                    community_filter=normalized_community_id,
                    diagnostics=timeout_diagnostics,
                ),
                diagnostics=timeout_diagnostics,
                normalized_query=normalized_query,
                community_filter=normalized_community_id,
                status="timeout",
            )
        items, fallback_diagnostics, status = fallback
        diagnostics = {**timeout_diagnostics, **fallback_diagnostics}
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.warning(
            "MCP post search failed trace_id=%s user_id=%s community_id=%s error_type=%s fallback_reason=%s latency_ms=%s",
            trace_id,
            user_id,
            community_id or "",
            type(exc).__name__,
            getattr(exc, "diagnostics", None).fallback_reason
            if isinstance(exc, SemanticSearchError)
            else str(exc)[:300],
            latency_ms,
        )
        items = []
        if isinstance(exc, SemanticSearchError):
            diagnostics = exc.diagnostics.to_dict()
            diagnostics.update(_search_mode_diagnostics(decision))
        else:
            diagnostics = {
                "searchMode": decision.searchMode,
                "searchModeReason": decision.reason,
                "queryType": decision.queryType,
                "normalizedQuery": normalized_query,
                "policyVersion": decision.policyVersion,
                "hybridEnabled": decision.hybridEnabled,
                "semanticEnabled": decision.semanticEnabled,
                "excludedPostIds": excluded_ids,
                "excludedResultCount": 0,
                "fallbackUsed": False,
                "fallbackReason": type(exc).__name__,
                "sqlHydrationMs": 0,
                "sqlHydrationSkipped": True,
                "sqlHydrationReason": "qdrant_payload_sufficient",
                "errorType": type(exc).__name__,
            }
        status = "failed"
        # Vector search is down or errored: serve keyword results instead of an error.
        fallback = await _run_keyword_fallback(
            normalized_query=normalized_query,
            community_id=retrieval_community_id,
            trace_id=trace_id,
            excluded_ids=excluded_ids,
            reason=str(diagnostics.get("fallbackReason") or type(exc).__name__)[:300],
        )
        if fallback is not None:
            items, fallback_diagnostics, status = fallback
            diagnostics = {**diagnostics, **fallback_diagnostics}

    latency_ms = round((time.perf_counter() - started_at) * 1000)
    result_mapping_started_at = time.perf_counter()
    if status == "failed":
        formatted_text = (
            "Search could not reach the semantic index right now. "
            "Please try again in a moment."
        )
    elif status == "disabled":
        formatted_text = (
            "Searching community discussions is temporarily switched off, so I can't look up "
            "peer posts right now."
        )
    else:
        formatted_text = "No matching posts found." if not items else _format_search_results(items)
    result_mapping_ms = round((time.perf_counter() - result_mapping_started_at) * 1000)
    logger.info(
        "MCP post search completed trace_id=%s user_id=%s community_id=%s query_length=%s normalized_query_length=%s result_count=%s status=%s latency_ms=%s",
        trace_id,
        user_id,
        community_id or "",
        len(query or ""),
        len(normalized_query),
        len(items),
        status,
        latency_ms,
    )

    timing = _search_tool_timing(
        duration_ms=latency_ms,
        status=status,
        result_count=len(items),
        normalized_query=normalized_query,
        community_filter=normalized_community_id,
        diagnostics={**diagnostics, "resultMappingDurationMs": result_mapping_ms},
    )
    return SearchPostsToolResult(
        text=formatted_text,
        items=[item for item in items if isinstance(item, dict)],
        timing=timing,
        diagnostics=diagnostics,
        normalized_query=normalized_query,
        community_filter=normalized_community_id,
        status=status,
    )


def _coerce_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _normalize_post_ids(values: Optional[list[str]]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        post_id = str(value or "").strip()
        if not post_id or post_id in seen:
            continue
        seen.add(post_id)
        normalized.append(post_id)
    return normalized


def _effective_peer_top_k() -> int:
    return 3 if settings.rag_hard_budget_exceeded else settings.rag_peer_posts_top_k


def _effective_semantic_top_k() -> int:
    if settings.rag_hard_budget_exceeded:
        return 3
    return settings.semantic_final_top_k or _effective_peer_top_k()


def _effective_hybrid_final_top_k() -> int:
    if settings.rag_hard_budget_exceeded:
        return 3
    return settings.hybrid_final_top_k or _effective_peer_top_k()


def _search_config() -> SearchConfig:
    return SearchConfig(
        use_hybrid_search=settings.use_hybrid_search,
        default_search_mode=settings.default_search_mode,
        semantic_enabled=settings.rag_peer_posts_enabled,
    )


async def _run_semantic_post_search(
    *,
    normalized_query: str,
    community_id: str | None,
    excluded_ids: list[str],
    decision: SearchModeDecision,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics

    semantic_response = await asyncio.wait_for(
        asyncio.to_thread(
            semantic_search_posts_with_diagnostics,
            query=normalized_query,
            top_k=_effective_semantic_top_k(),
            community_id=community_id,
            exclude_post_ids=excluded_ids,
        ),
        timeout=SEARCH_TIMEOUT_SECONDS,
    )
    items = [item.to_dict() for item in semantic_response.items]
    diagnostics = semantic_response.diagnostics.to_dict()
    diagnostics.update(_search_mode_diagnostics(decision))
    return items, diagnostics, "succeeded"


async def _run_hybrid_post_search(
    *,
    normalized_query: str,
    community_id: str | None,
    trace_id: str | None,
    excluded_ids: list[str],
    decision: SearchModeDecision,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    from app.prototypes.semantic_posts.hybrid import hybrid_merge_results
    from app.prototypes.semantic_posts.internal_api import fetch_current_search
    from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics
    from app.services.search_topic_map import evaluate_search_quality

    hybrid_started_at = time.perf_counter()
    candidate_top_k = max(settings.hybrid_candidate_top_k, _effective_hybrid_final_top_k())

    semantic_started_at = time.perf_counter()
    semantic_response = await asyncio.wait_for(
        asyncio.to_thread(
            semantic_search_posts_with_diagnostics,
            query=normalized_query,
            top_k=candidate_top_k,
            community_id=community_id,
            exclude_post_ids=excluded_ids,
        ),
        timeout=SEARCH_TIMEOUT_SECONDS,
    )
    semantic_ms = round((time.perf_counter() - semantic_started_at) * 1000)
    semantic_items = [
        item.to_dict()
        for item in semantic_response.items
        if _is_visible_peer_post(item.to_dict())
    ]

    keyword_started_at = time.perf_counter()
    try:
        keyword_items = await fetch_current_search(
            query=normalized_query,
            limit=candidate_top_k,
            community_id=community_id,
            trace_id=trace_id,
        )
        keyword_status = "ok"
        fallback_used = False
        fallback_reason = None
    except Exception as exc:
        keyword_items = []
        keyword_status = "error"
        fallback_used = True
        fallback_reason = f"keyword_search_{type(exc).__name__}"
        logger.warning(
            "Hybrid keyword search failed; continuing with semantic candidates trace_id=%s error_type=%s error=%s",
            trace_id,
            type(exc).__name__,
            exc,
        )
    keyword_ms = round((time.perf_counter() - keyword_started_at) * 1000)
    keyword_items = [
        item
        for item in keyword_items
        if _is_visible_peer_post(item) and _keyword_score(item) >= settings.hybrid_search_min_keyword_score
    ]

    fusion_started_at = time.perf_counter()
    merged = hybrid_merge_results(
        current_results=keyword_items,
        qdrant_results=semantic_items,
        limit=_effective_hybrid_final_top_k(),
        rrf_k=settings.hybrid_search_rrf_k,
        current_weight=settings.hybrid_search_keyword_weight,
        qdrant_weight=settings.hybrid_search_qdrant_weight,
    )
    fusion_ms = round((time.perf_counter() - fusion_started_at) * 1000)
    excluded_set = set(excluded_ids)
    items = [item for item in merged if str(item.get("postId") or "") not in excluded_set]

    quality = evaluate_search_quality(normalized_query, items)
    semantic_diagnostics = semantic_response.diagnostics.to_dict()
    diagnostics = {
        **semantic_diagnostics,
        **_search_mode_diagnostics(decision),
        "searchMode": SearchMode.HYBRID,
        "fallbackUsed": fallback_used,
        "fallbackReason": fallback_reason,
        "resultCount": len(items),
        "qualityLabel": quality.qualityLabel,
        "qualityScore": quality.qualityScore,
        "qualityReason": (
            f"Hybrid selected because query is {decision.queryType}; {quality.qualityReason}"
        ).strip(),
        "matchedTerms": list(quality.matchedTerms),
        "unmatchedExpectedTerms": list(quality.unmatchedExpectedTerms),
        "resultEvaluations": [item.to_dict() for item in quality.resultEvaluations],
        "hybrid": {
            "semanticCandidateCount": len(semantic_items),
            "keywordCandidateCount": len(keyword_items),
            "dedupedCandidateCount": len({str(item.get("postId") or "") for item in [*semantic_items, *keyword_items] if item.get("postId")}),
            "finalCount": len(items),
            "fusionMethod": "rrf",
            "semanticMs": semantic_ms,
            "keywordMs": keyword_ms,
            "fusionMs": fusion_ms,
            "totalMs": round((time.perf_counter() - hybrid_started_at) * 1000),
            "keywordStatus": keyword_status,
            "rrfK": settings.hybrid_search_rrf_k,
            "semanticWeight": settings.hybrid_search_qdrant_weight,
            "keywordWeight": settings.hybrid_search_keyword_weight,
        },
    }
    return items, diagnostics, "fallback" if fallback_used else "succeeded"


async def _run_keyword_fallback(
    *,
    normalized_query: str,
    community_id: str | None,
    trace_id: str | None,
    excluded_ids: list[str],
    reason: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], str] | None:
    """Keyword search through the .NET API, used when vector retrieval failed.

    Returns ``(items, extra_diagnostics, "fallback")``, or ``None`` when the keyword
    search is unavailable too, so the caller can report the original failure.
    """
    from app.prototypes.semantic_posts.internal_api import fetch_current_search

    limit = _effective_semantic_top_k()
    started_at = time.perf_counter()
    try:
        keyword_items = await asyncio.wait_for(
            fetch_current_search(
                query=normalized_query,
                limit=limit + len(excluded_ids),
                community_id=community_id,
                trace_id=trace_id,
            ),
            timeout=SEARCH_FALLBACK_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning(
            "Keyword fallback search failed trace_id=%s error_type=%s",
            trace_id,
            type(exc).__name__,
        )
        return None

    excluded = set(excluded_ids)
    items = [
        {**item, "source": "keyword_fallback"}
        for item in keyword_items
        if _is_visible_peer_post(item) and str(item.get("postId") or "") not in excluded
    ][:limit]
    keyword_ms = round((time.perf_counter() - started_at) * 1000)
    logger.warning(
        "Vector post search unavailable; served keyword fallback trace_id=%s reason=%s result_count=%s keyword_ms=%s",
        trace_id,
        reason,
        len(items),
        keyword_ms,
    )
    return (
        items,
        {
            "searchMode": "sql_fallback",
            "transport": "http",
            "fallbackUsed": True,
            "fallbackReason": reason,
            "keywordFallbackMs": keyword_ms,
            "resultCount": len(items),
        },
        "fallback",
    )


def _search_mode_diagnostics(decision: SearchModeDecision) -> dict[str, Any]:
    return {
        "searchMode": decision.searchMode,
        "searchModeReason": decision.reason,
        "queryType": decision.queryType,
        "normalizedQuery": decision.normalizedQuery,
        "policyVersion": decision.policyVersion,
        "hybridEnabled": decision.hybridEnabled,
        "semanticEnabled": decision.semanticEnabled,
    }


def _is_visible_peer_post(item: dict[str, Any]) -> bool:
    status = str(item.get("status") or "published").lower()
    visibility = str(item.get("visibility") or "public").lower()
    moderation = str(item.get("moderationStatus") or item.get("moderation_status") or "approved").lower()
    is_deleted = bool(item.get("isDeleted") or item.get("is_deleted") or False)
    return (
        status == "published"
        and visibility == "public"
        and moderation == "approved"
        and not is_deleted
    )


def _keyword_score(item: dict[str, Any]) -> float:
    value = item.get("keywordScore") or item.get("score") or 1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def _search_tool_timing(
    *,
    duration_ms: int,
    status: str,
    result_count: int,
    normalized_query: str,
    community_filter: str,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    metadata = {
        "normalizedQuery": normalized_query,
        "communityFilter": community_filter,
        "mcpClientDurationMs": duration_ms,
        "mcpServerDurationMs": diagnostics.get("mcpServerDurationMs"),
        "backendApiDurationMs": diagnostics.get("backendApiDurationMs")
        or diagnostics.get("totalBackendMs"),
        "backendSqlDurationMs": diagnostics.get("backendSqlDurationMs")
        or diagnostics.get("sqlMs"),
        "embeddingMs": diagnostics.get("embeddingMs"),
        "embeddingCacheHit": diagnostics.get("embeddingCacheHit"),
        "embeddingCacheLookupMs": diagnostics.get("embeddingCacheLookupMs"),
        "embeddingProviderMs": diagnostics.get("embeddingProviderMs"),
        "qdrantSearchMs": diagnostics.get("qdrantSearchMs"),
        "qdrantResultMappingMs": diagnostics.get("qdrantResultMappingMs"),
        "qdrantLimit": diagnostics.get("qdrantLimit"),
        "qdrantPayloadFields": diagnostics.get("qdrantPayloadFields"),
        "sqlHydrationMs": diagnostics.get("sqlHydrationMs"),
        "sqlHydrationSkipped": diagnostics.get("sqlHydrationSkipped"),
        "sqlHydrationReason": diagnostics.get("sqlHydrationReason"),
        "resultMappingDurationMs": diagnostics.get("resultMappingDurationMs")
        or diagnostics.get("qdrantResultMappingMs")
        or diagnostics.get("mappingMs"),
        "serializationDurationMs": diagnostics.get("serializationDurationMs")
        or diagnostics.get("serializationMs"),
        "cacheHit": diagnostics.get("cacheHit"),
        "cacheLookupMs": diagnostics.get("cacheLookupMs"),
        "cacheKeyVersion": diagnostics.get("cacheKeyVersion"),
        "fallbackUsed": diagnostics.get("fallbackUsed"),
        "fallbackReason": diagnostics.get("fallbackReason"),
        "searchModeReason": diagnostics.get("searchModeReason"),
        "queryType": diagnostics.get("queryType"),
        "policyVersion": diagnostics.get("policyVersion"),
        "hybridEnabled": diagnostics.get("hybridEnabled"),
        "semanticEnabled": diagnostics.get("semanticEnabled"),
        "hybrid": diagnostics.get("hybrid"),
        "excludedPostIds": diagnostics.get("excludedPostIds"),
        "excludedResultCount": diagnostics.get("excludedResultCount"),
        "qualityLabel": diagnostics.get("qualityLabel"),
        "detectedTopic": diagnostics.get("detectedTopic"),
        "primaryCommunity": diagnostics.get("primaryCommunity"),
        "secondaryTopics": diagnostics.get("secondaryTopics"),
        "expectedTerms": diagnostics.get("expectedTerms"),
        "matchedTerms": diagnostics.get("matchedTerms"),
        "unmatchedExpectedTerms": diagnostics.get("unmatchedExpectedTerms"),
        "qualityScore": diagnostics.get("qualityScore"),
        "qualityReason": diagnostics.get("qualityReason"),
        "resultEvaluations": diagnostics.get("resultEvaluations"),
        "errorType": diagnostics.get("errorType"),
        "queryVectorSize": diagnostics.get("queryVectorSize"),
        "minScore": diagnostics.get("minScore"),
        "belowThresholdCount": diagnostics.get("belowThresholdCount"),
        "staleRemovedCount": diagnostics.get("staleRemovedCount"),
        "visibilityCheck": diagnostics.get("visibilityCheck"),
        "transport": diagnostics.get("transport") or "in_process",
        "searchMode": diagnostics.get("searchMode"),
        "ragMode": diagnostics.get("ragMode"),
        "sourceType": "peer_post",
        "trustLevel": "peer_experience",
        "allowedAnswerBehavior": "peer_support_only",
    }
    return {
        "toolName": SEARCH_TOOL_NAME,
        "durationMs": duration_ms,
        "status": status,
        "resultCount": result_count,
        "searchMode": metadata.get("searchMode"),
        "metadata": {key: value for key, value in metadata.items() if value is not None},
    }


async def _maybe_merge_hybrid_results(
    *,
    current_items: list[dict[str, Any]],
    query: str,
    community_id: Optional[str],
    trace_id: str | None,
) -> list[dict[str, Any]]:
    if not settings.use_hybrid_search:
        return current_items

    try:
        from app.prototypes.semantic_posts.hybrid import hybrid_merge_results
        from app.prototypes.semantic_posts.service import semantic_search_posts

        qdrant_results = await asyncio.to_thread(
            semantic_search_posts,
            query=query,
            top_k=10,
            community_id=normalize_community_id(community_id),
        )
        qdrant_items = [result.to_dict() for result in qdrant_results]
        merged = hybrid_merge_results(
            current_results=current_items,
            qdrant_results=qdrant_items,
            limit=5,
            rrf_k=60,
            current_weight=1.0,
            qdrant_weight=settings.hybrid_search_qdrant_weight,
        )
        logger.info(
            "Hybrid post search completed trace_id=%s community_id=%s keyword_count=%s qdrant_count=%s merged_count=%s",
            trace_id,
            community_id,
            len(current_items),
            len(qdrant_items),
            len(merged),
        )
        return merged
    except Exception as exc:
        logger.warning(
            "Hybrid post search failed; falling back to keyword results trace_id=%s community_id=%s error_type=%s error=%s",
            trace_id,
            community_id,
            type(exc).__name__,
            exc,
        )
        return current_items


def _format_search_results(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    show_source = settings.app_env == "dev"

    for item in items:
        title = item.get("title", "")
        excerpt = item.get("excerpt", "")
        community = item.get("communityName", "")
        source = item.get("source", "")
        why_matched = item.get("whyMatched", "")
        source_tag = f" [{source}]" if show_source and source else ""
        why = f" Why this matched: {why_matched}" if why_matched else ""
        lines.append(f"- {title}: {excerpt} ({community}){source_tag}{why}")

    return "\n".join(lines)
