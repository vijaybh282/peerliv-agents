import asyncio
import logging
import re
import time
from typing import Any, Optional

import httpx

from app.config import settings
from app.services.langsmith_tracing import (
    safe_trace_fields,
    summarize_text_output,
    traceable,
)

logger = logging.getLogger(__name__)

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
    "fall",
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
    "blood sugar": ["diabetes", "glucose", "hba1c", "sugar levels"],
    "sugar level": ["diabetes", "glucose", "hba1c", "blood sugar"],
    "sugar levels": ["diabetes", "glucose", "hba1c", "blood sugar"],
    "hair fall": ["hair loss", "hair shedding"],
    "hairfall": ["hair loss", "hair shedding"],
    "brain fog": ["memory", "concentration", "thyroid"],
    "insulin resistance": ["pcos", "diabetes", "metformin"],
}

_TOKEN_EXPANSIONS = {
    "diet": ["food", "nutrition", "meal", "meals", "eating"],
    "diabetes": ["blood sugar", "glucose", "hba1c", "sugar"],
    "fatigue": ["tired", "tiredness", "exhausted", "energy"],
    "hair": ["hair loss", "hair fall", "shedding"],
    "pcos": ["polycystic", "hormones", "androgen", "insulin resistance"],
    "sugar": ["diabetes", "glucose", "hba1c"],
    "thyroid": ["hypothyroidism", "hyperthyroidism", "hashimoto", "tsh"],
    "tiredness": ["fatigue", "tired", "exhausted", "energy"],
    "tired": ["fatigue", "tiredness", "exhausted", "energy"],
}


def _headers(trace_id: str | None = None, user_id: str | None = None) -> dict[str, str]:
    headers = {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }
    if trace_id:
        headers["x-trace-id"] = trace_id
    if user_id:
        headers["x-user-id"] = user_id
    return headers


def normalize_post_search_query(message: str) -> str:
    """Extract useful search terms from conversational search requests."""
    original = message or ""
    lowered = original.lower()
    cleaned = _SEARCH_COMMAND_RE.sub(" ", lowered).replace("-", " ")

    terms: list[str] = []

    def add_term(value: str) -> None:
        term = re.sub(r"\s+", " ", value.strip().lower())
        if len(term) < 2 or term in _SEARCH_STOPWORDS:
            return
        if term not in terms:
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

    return " ".join(terms[:20]) or original.strip()


@traceable(
    name="internal_api:community/match",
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
    url = f"{settings.peerliv_api_base}/api/internal/ai/community/match"
    started_at = time.perf_counter()

    async with httpx.AsyncClient(timeout=10.0, verify=False) as client:
        try:
            response = await client.post(
                url,
                json={"message": message},
                headers=_headers(trace_id, user_id),
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            logger.error(
                "Internal AI community match returned non-success trace_id=%s user_id=%s status_code=%s latency_ms=%s",
                trace_id,
                user_id,
                exc.response.status_code,
                latency_ms,
            )
            raise
        except httpx.RequestError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            logger.error(
                "Internal AI community match request failed trace_id=%s user_id=%s error_type=%s latency_ms=%s",
                trace_id,
                user_id,
                type(exc).__name__,
                latency_ms,
            )
            raise

    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "Internal AI community match completed trace_id=%s user_id=%s community_name=%s latency_ms=%s",
        trace_id,
        user_id,
        data.get("communityName"),
        latency_ms,
    )
    return data["communityName"]


@traceable(
    name="internal_api:posts/search",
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
) -> str:
    url = f"{settings.peerliv_api_base}/api/internal/ai/posts/search"
    normalized_query = normalize_post_search_query(query)
    started_at = time.perf_counter()

    async with httpx.AsyncClient(timeout=10.0, verify=False) as client:
        try:
            response = await client.post(
                url,
                json={
                    "query": normalized_query,
                    "communityId": community_id,
                    "limit": 5,
                },
                headers=_headers(trace_id, user_id),
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            logger.error(
                "Internal AI post search returned non-success trace_id=%s user_id=%s community_id=%s status_code=%s query_length=%s normalized_query_length=%s latency_ms=%s",
                trace_id,
                user_id,
                community_id,
                exc.response.status_code,
                len(query or ""),
                len(normalized_query),
                latency_ms,
            )
            raise
        except httpx.RequestError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            logger.error(
                "Internal AI post search request failed trace_id=%s user_id=%s community_id=%s error_type=%s query_length=%s normalized_query_length=%s latency_ms=%s",
                trace_id,
                user_id,
                community_id,
                type(exc).__name__,
                len(query or ""),
                len(normalized_query),
                latency_ms,
            )
            raise

    current_items = data.get("items", [])
    items = await _maybe_merge_hybrid_results(
        current_items=current_items,
        query=normalized_query,
        community_id=community_id,
        trace_id=trace_id,
    )
    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "Internal AI post search completed trace_id=%s user_id=%s community_id=%s query_length=%s normalized_query_length=%s result_count=%s latency_ms=%s hybrid=%s",
        trace_id,
        user_id,
        community_id,
        len(query or ""),
        len(normalized_query),
        len(items),
        latency_ms,
        settings.use_hybrid_search,
    )

    if not items:
        return "No matching posts found."

    return _format_search_results(items)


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
            community_id=community_id,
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
        source_tag = f" [{source}]" if show_source and source else ""
        lines.append(f"- {title}: {excerpt} ({community}){source_tag}")

    return "\n".join(lines)
