from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

POLICY_VERSION = "search-mode-policy-v1"


class SearchMode:
    NONE = "none"
    QDRANT_SEMANTIC = "qdrant_semantic"
    HYBRID = "hybrid"


class SearchQueryType:
    BROAD_TOPIC_LOOKUP = "broad_topic_lookup"
    KEYWORD_RICH_LOOKUP = "keyword_rich_lookup"
    LIVED_EXPERIENCE_LOOKUP = "lived_experience_lookup"
    SYMPTOM_EXPERIENCE_LOOKUP = "symptom_experience_lookup"
    FOLLOW_UP_LOOKUP = "follow_up_lookup"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    SAFETY_ROUTE = "safety_route"
    # Peer post search is switched off (RAG_PEER_POSTS_ENABLED=false).
    SWITCHED_OFF = "switched_off"


@dataclass(frozen=True)
class SearchConfig:
    use_hybrid_search: bool
    default_search_mode: str = SearchMode.QDRANT_SEMANTIC
    semantic_enabled: bool = True


@dataclass(frozen=True)
class SearchModeDecision:
    searchMode: str
    queryType: str
    reason: str
    normalizedQuery: str
    policyVersion: str = POLICY_VERSION
    hybridEnabled: bool = False
    semanticEnabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "searchMode": self.searchMode,
            "queryType": self.queryType,
            "reason": self.reason,
            "normalizedQuery": self.normalizedQuery,
            "policyVersion": self.policyVersion,
            "hybridEnabled": self.hybridEnabled,
            "semanticEnabled": self.semanticEnabled,
        }


_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_SEARCH_PREFIXES = (
    "search peer discussions about",
    "find discussions about",
    "search posts about",
    "find posts about",
    "show posts about",
    "posts about",
    "search",
    "find",
    "show",
)

_BROAD_TERMS = {
    "acne",
    "alarms",
    "blood sugar",
    "cgm",
    "diabetes",
    "diet",
    "diets",
    "exercise",
    "fatigue",
    "food",
    "hair fall",
    "hba1c",
    "insulin resistance",
    "meal",
    "meals",
    "metformin",
    "pcos",
    "periods",
    "symptoms",
    "thyroid",
    "tsh",
}

_CONDITION_TERMS = {"pcos", "diabetes", "thyroid", "hba1c", "tsh", "metformin", "cgm"}
_CATEGORY_TERMS = {
    "diet",
    "diets",
    "food",
    "meal",
    "meals",
    "exercise",
    "fatigue",
    "symptoms",
    "hair fall",
    "acne",
    "periods",
    "blood sugar",
    "alarms",
    "insulin resistance",
}

_LIVED_EXPERIENCE_INDICATORS = (
    "did anyone",
    "anyone else",
    "people felt",
    "felt the same",
    "similar to",
    "going through",
    "scared after",
    "isolated",
    "struggling with",
    "trouble sleeping after",
    "how others handled",
    "experiences with",
)

_SYMPTOM_EXPERIENCE_INDICATORS = (
    "after starting treatment",
    "after diagnosis",
    "after their diagnosis",
    "after my diagnosis",
)

_FOLLOW_UP_INDICATORS = (
    "summarize top 3",
    "show more like first one",
    "any more like this",
    "explain these results",
    "compare these posts",
)

_SEARCH_WORDS = ("search", "find", "show", "posts")


def normalize_search_query(query: str) -> str:
    lowered = (query or "").strip().lower()
    cleaned = _PUNCTUATION_RE.sub(" ", lowered)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    for prefix in _SEARCH_PREFIXES:
        if cleaned.startswith(prefix + " "):
            cleaned = cleaned[len(prefix) :].strip()
            break

    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def classify_search_query_type(normalized_query: str) -> str:
    query = normalize_search_query(normalized_query)
    if not query:
        return SearchQueryType.AMBIGUOUS

    if _contains_any(query, _FOLLOW_UP_INDICATORS):
        return SearchQueryType.FOLLOW_UP_LOOKUP

    if _contains_any(query, _LIVED_EXPERIENCE_INDICATORS):
        return SearchQueryType.LIVED_EXPERIENCE_LOOKUP

    if _contains_any(query, _SYMPTOM_EXPERIENCE_INDICATORS):
        return SearchQueryType.SYMPTOM_EXPERIENCE_LOOKUP

    tokens = query.split()
    has_condition = _contains_any(query, _CONDITION_TERMS)
    has_category = _contains_any(query, _CATEGORY_TERMS)
    has_search_word = any(word in tokens for word in _SEARCH_WORDS)
    broad_matches = sum(1 for term in _BROAD_TERMS if _term_in_query(query, term))

    if has_search_word and broad_matches >= 2:
        return SearchQueryType.KEYWORD_RICH_LOOKUP

    if has_condition and has_category:
        return SearchQueryType.BROAD_TOPIC_LOOKUP

    if len(tokens) <= 5 and _contains_any(query, _BROAD_TERMS):
        return SearchQueryType.BROAD_TOPIC_LOOKUP

    if has_search_word or broad_matches >= 2:
        return SearchQueryType.KEYWORD_RICH_LOOKUP

    return SearchQueryType.AMBIGUOUS


def choose_search_mode(
    query: str,
    intent: str,
    safety_classification: dict[str, Any] | None,
    config: SearchConfig,
) -> SearchModeDecision:
    normalized_query = normalize_search_query(query)
    safety = safety_classification or {}
    if _requires_safety_route(safety):
        return SearchModeDecision(
            searchMode=SearchMode.NONE,
            queryType=SearchQueryType.SAFETY_ROUTE,
            reason="Safety route required",
            normalizedQuery=normalized_query,
            hybridEnabled=config.use_hybrid_search,
            semanticEnabled=config.semantic_enabled,
        )

    if not config.semantic_enabled:
        # The kill switch for peer content. It used to be recorded here and then ignored, so an
        # explicit "find posts about ..." still searched with the switch off.
        return SearchModeDecision(
            searchMode=SearchMode.NONE,
            queryType=SearchQueryType.SWITCHED_OFF,
            reason="Peer post search is switched off",
            normalizedQuery=normalized_query,
            hybridEnabled=config.use_hybrid_search,
            semanticEnabled=False,
        )

    if intent != "search_posts":
        return SearchModeDecision(
            searchMode=SearchMode.NONE,
            queryType=SearchQueryType.UNSUPPORTED,
            reason="Intent is not peer post search",
            normalizedQuery=normalized_query,
            hybridEnabled=config.use_hybrid_search,
            semanticEnabled=config.semantic_enabled,
        )

    query_type = classify_search_query_type(normalized_query)
    if query_type in {
        SearchQueryType.BROAD_TOPIC_LOOKUP,
        SearchQueryType.KEYWORD_RICH_LOOKUP,
    }:
        if config.use_hybrid_search:
            return SearchModeDecision(
                searchMode=SearchMode.HYBRID,
                queryType=query_type,
                reason="Broad/keyword-rich topic lookup and hybrid rollout enabled",
                normalizedQuery=normalized_query,
                hybridEnabled=True,
                semanticEnabled=config.semantic_enabled,
            )
        return SearchModeDecision(
            searchMode=SearchMode.QDRANT_SEMANTIC,
            queryType=query_type,
            reason="Hybrid suggested but disabled by rollout flag",
            normalizedQuery=normalized_query,
            hybridEnabled=False,
            semanticEnabled=config.semantic_enabled,
        )

    if query_type in {
        SearchQueryType.LIVED_EXPERIENCE_LOOKUP,
        SearchQueryType.SYMPTOM_EXPERIENCE_LOOKUP,
        SearchQueryType.FOLLOW_UP_LOOKUP,
    }:
        return SearchModeDecision(
            searchMode=SearchMode.QDRANT_SEMANTIC,
            queryType=query_type,
            reason="Experience/similarity-style query",
            normalizedQuery=normalized_query,
            hybridEnabled=config.use_hybrid_search,
            semanticEnabled=config.semantic_enabled,
        )

    return SearchModeDecision(
        searchMode=config.default_search_mode or SearchMode.QDRANT_SEMANTIC,
        queryType=SearchQueryType.AMBIGUOUS,
        reason="Default fallback to semantic search",
        normalizedQuery=normalized_query,
        hybridEnabled=config.use_hybrid_search,
        semanticEnabled=config.semantic_enabled,
    )


def _contains_any(query: str, terms: tuple[str, ...] | set[str]) -> bool:
    return any(_term_in_query(query, term) for term in terms)


def _term_in_query(query: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", query) is not None


def _requires_safety_route(safety: dict[str, Any]) -> bool:
    return bool(
        safety.get("requires_safety_route")
        or safety.get("requiresSafetyRoute")
        or safety.get("retrievalSkippedForSafety")
        or safety.get("crisis")
        or safety.get("blocked")
    )
