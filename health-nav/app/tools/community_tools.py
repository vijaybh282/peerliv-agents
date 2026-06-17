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
from shared.mcp_client import call_mcp_tool

logger = logging.getLogger(__name__)

SEARCH_TOOL_NAME = "search_community_posts"
SEARCH_WARNING_THRESHOLD_MS = 1500
SEARCH_SLOW_THRESHOLD_MS = 2000
SEARCH_TIMEOUT_SECONDS = settings.search_posts_timeout_seconds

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

_KNOWN_COMMUNITY_IDS = {
    "acne-skin",
    "acne_skin",
    "diabetes",
    "general",
    "mental-health",
    "pcos",
    "thyroid",
}

_COMMUNITY_ID_ALIASES = {
    "acne": "acne-skin",
    "acne skin": "acne-skin",
    "acne_skin": "acne-skin",
    "skin": "acne-skin",
    "skin health": "acne-skin",
    "skincare": "acne-skin",
    "mental health": "mental-health",
    "mental-health": "mental-health",
    "real people not medical websites": "general",
    "real-people-not-medical-websites": "general",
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
    if not community_id:
        return "general"

    cleaned = re.sub(r"\s+", " ", community_id.strip().lower())
    if cleaned in _COMMUNITY_ID_ALIASES:
        return _COMMUNITY_ID_ALIASES[cleaned]

    slug = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    if slug in _COMMUNITY_ID_ALIASES:
        return _COMMUNITY_ID_ALIASES[slug]
    if slug in _KNOWN_COMMUNITY_IDS:
        return slug

    logger.warning(
        "Unknown community_id received by health-nav; falling back to general community_id=%s",
        community_id,
    )
    return "general"


def normalize_post_search_query(message: str) -> str:
    """Extract useful search terms from conversational search requests."""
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
) -> SearchPostsToolResult:
    from app.prototypes.semantic_posts.service import (
        SemanticSearchError,
        semantic_search_posts_with_diagnostics,
    )
    normalized_query = normalize_post_search_query(query)
    excluded_ids = _normalize_post_ids(exclude_post_ids)
    # Cross-community search is the default. Keep the incoming community_id for
    # logging, but do not use it as a semantic filter.
    normalized_community_id = ""
    started_at = time.perf_counter()
    try:
        semantic_response = await asyncio.wait_for(
            asyncio.to_thread(
                semantic_search_posts_with_diagnostics,
                query=normalized_query,
                top_k=_effective_peer_top_k(),
                community_id=None,
                exclude_post_ids=excluded_ids,
            ),
            timeout=SEARCH_TIMEOUT_SECONDS,
        )
        items = [item.to_dict() for item in semantic_response.items]
        diagnostics = semantic_response.diagnostics.to_dict()
        status = "succeeded"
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
                diagnostics={
                    "searchMode": "qdrant_semantic",
                    "excludedPostIds": excluded_ids,
                    "excludedResultCount": 0,
                    "fallbackUsed": False,
                    "fallbackReason": "search_posts_timeout",
                    "sqlHydrationMs": 0,
                    "sqlHydrationSkipped": True,
                    "sqlHydrationReason": "qdrant_payload_sufficient",
                    "errorType": "TimeoutError",
                },
            ),
            diagnostics={
                "searchMode": "qdrant_semantic",
                "excludedPostIds": excluded_ids,
                "excludedResultCount": 0,
                "fallbackUsed": False,
                "fallbackReason": "search_posts_timeout",
                "sqlHydrationMs": 0,
                "sqlHydrationSkipped": True,
                "sqlHydrationReason": "qdrant_payload_sufficient",
                "errorType": "TimeoutError",
            },
            normalized_query=normalized_query,
            community_filter=normalized_community_id,
            status="timeout",
        )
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
        else:
            diagnostics = {
                "searchMode": "qdrant_semantic",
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

    latency_ms = round((time.perf_counter() - started_at) * 1000)
    result_mapping_started_at = time.perf_counter()
    if status == "failed":
        formatted_text = (
            "Search could not reach the semantic index right now. "
            "Please try again in a moment."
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
