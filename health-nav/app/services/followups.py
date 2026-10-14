import re
from dataclasses import dataclass

from app.schemas.chat import ConversationTurnContext
from app.schemas.state import AgentState


_MORE_SEARCH_RE = re.compile(
    r"\b(show|find|get|give|more|another|similar)\b.*\b(more|similar|like that|results?|posts?|threads?|discussions?)\b|"
    r"^\s*(show\s+)?more(\s+like\s+that)?\s*$",
    re.IGNORECASE,
)
_SUMMARIZE_SEARCH_RE = re.compile(
    r"\b(summarize|summarise|summary|recap|top\s+\d+|first\s+\d+|best\s+\d+)\b",
    re.IGNORECASE,
)
_SEARCH_RELATED_RE = re.compile(
    r"\b(related|similar|nearby|broader|more like this)\b.*\b(posts?|threads?|discussions?|results?)\b|"
    r"\bsearch\s+(related|similar)\b",
    re.IGNORECASE,
)
_EXPLAIN_RESULTS_RE = re.compile(
    r"\b(explain|why|what do these mean|help me understand)\b.*\b(results?|posts?|these|them)\b",
    re.IGNORECASE,
)
_COMMUNITY_FILTER_RE = re.compile(
    r"\b(?:only\s+)?(?:in|within|under|from)\s+([a-z][a-z0-9 -]{1,40})\b|"
    r"\b([a-z][a-z0-9 -]{1,40})\s+only\b",
    re.IGNORECASE,
)
_REWRITE_RE = re.compile(r"\b(rewrite|draft|post|title|anonymous|gentle|warmer|shorter|clearer)\b", re.IGNORECASE)
_SHORTER_RE = re.compile(r"\b(shorter|concise|trim|brief|summari[sz]e)\b", re.IGNORECASE)
_ANONYMOUS_RE = re.compile(r"\b(anonymous|anonymize|privacy|private|less identifying|remove details)\b", re.IGNORECASE)
_TONE_RE = re.compile(r"\b(gentle|warmer|softer|kinder|friendly|supportive)\b", re.IGNORECASE)
_TITLE_RE = re.compile(r"\b(title|headline)\b", re.IGNORECASE)
_REWRITE_SAFETY_FOLLOWUP_RE = re.compile(
    r"\b(phone|email|contact|address|full name|keep my|include my|medical advice|diagnos|treatment instruction|preserve)\b",
    re.IGNORECASE,
)
_WHY_RE = re.compile(r"\b(why|how come|reason)\b", re.IGNORECASE)
_ANOTHER_RE = re.compile(r"\b(another|different|alternative|else|other|suitable)\b", re.IGNORECASE)
_COMPARE_RE = re.compile(r"\b(compare|difference|versus|vs\.?|which one)\b", re.IGNORECASE)
_TAGS_RE = re.compile(r"\b(tags?|topics?|labels?)\b", re.IGNORECASE)
# Used only to decide that a message *needs* earlier search results. Deliberately
# narrower than _MORE_SEARCH_RE: "find/show/get/give ... posts" is how a brand-new
# search is phrased, so those verbs must not count as a reference to a prior search.
_MORE_FOLLOW_UP_RE = re.compile(
    r"\b(more|another|similar)\b.*\b(more|similar|like that|results?|posts?|threads?|discussions?)\b|"
    r"^\s*(show\s+)?more(\s+like\s+that)?\s*[?.!]?\s*$",
    re.IGNORECASE,
)
# A message that is nothing but a community filter ("only in PCOS", "diabetes only").
_COMMUNITY_REFINEMENT_ONLY_RE = re.compile(
    r"^\s*(?:(?:only|just)\s+)?(?:in|within|under|from)\s+[a-z][a-z0-9 -]{1,40}\s*[?.!]?\s*$|"
    r"^\s*[a-z][a-z0-9 -]{1,40}\s+only\s*[?.!]?\s*$",
    re.IGNORECASE,
)
_SIMPLIFY_RE = re.compile(
    r"\b(simple|simpler|simply|plain|easier|rephrase|clarify|explain|what do you mean)\b",
    re.IGNORECASE,
)

_COMMUNITY_ALIASES = {
    "acne": "skin-acne",
    "acne skin": "skin-acne",
    "acne-skin": "skin-acne",
    "skin": "skin-acne",
    "skin acne": "skin-acne",
    "skin health": "skin-acne",
    "skincare": "skin-acne",
    "diabetes": "diabetes",
    "blood sugar": "diabetes",
    "glucose": "diabetes",
    "pcos": "pcos",
    "polycystic": "pcos",
    "thyroid": "thyroid",
    "mental health": "mental-health",
    "anxiety": "mental-health",
    "depression": "mental-health",
    "heart": "heart-health",
    "cardiac": "heart-health",
    "weight": "weight-management",
    "fitness": "fitness",
    "nutrition": "nutrition",
}


@dataclass(frozen=True)
class FollowUpResolution:
    intent: str
    action: str
    effective_message: str
    effective_community_id: str | None = None


def resolve_follow_up(state: AgentState) -> FollowUpResolution | None:
    context = state.request.recent_context
    if not context or not context.user_message and not context.assistant_response:
        return None

    message = _clean(state.request.message)
    if not message:
        return None

    previous_intent = context.previous_intent or context.intent or "unknown"
    community_id = state.request.community_id

    if previous_intent == "search_posts":
        extracted_community = _extract_community_id(message)
        if extracted_community:
            return FollowUpResolution(
                intent="search_posts",
                action="search_refine_community",
                effective_message=_search_query_from_context(context, message),
                effective_community_id=extracted_community,
            )

        if _SUMMARIZE_SEARCH_RE.search(message):
            return FollowUpResolution(
                intent="search_posts",
                action="summarize_search_results",
                effective_message=message,
                effective_community_id=community_id,
            )

        if _EXPLAIN_RESULTS_RE.search(message):
            return FollowUpResolution(
                intent="search_posts",
                action="explain_search_results",
                effective_message=message,
                effective_community_id=community_id,
            )

        if _SEARCH_RELATED_RE.search(message):
            return FollowUpResolution(
                intent="search_posts",
                action="search_related",
                effective_message=_search_query_from_context(context, message),
                effective_community_id=community_id,
            )

        if _MORE_SEARCH_RE.search(message):
            return FollowUpResolution(
                intent="search_posts",
                action="search_more",
                effective_message=_search_query_from_context(context, message),
                effective_community_id=community_id,
            )

        if _SIMPLIFY_RE.search(message) and context.assistant_response:
            return FollowUpResolution(
                intent="search_posts",
                action="simplify_response",
                effective_message=message,
                effective_community_id=community_id,
            )

    if previous_intent == "rewrite_post" and _is_rewrite_follow_up(message):
        return FollowUpResolution(
            intent="rewrite_post",
            action="revise_rewrite",
            effective_message=message,
            effective_community_id=community_id,
            )

    if previous_intent == "find_community":
        if _COMPARE_RE.search(message):
            return FollowUpResolution(
                intent="find_community",
                action="compare_communities",
                effective_message=message,
                effective_community_id=community_id,
            )

        if _TAGS_RE.search(message):
            return FollowUpResolution(
                intent="find_community",
                action="suggest_tags",
                effective_message=message,
                effective_community_id=community_id,
            )

        if _WHY_RE.search(message):
            return FollowUpResolution(
                intent="find_community",
                action="explain_community",
                effective_message=message,
                effective_community_id=community_id,
            )

        if _ANOTHER_RE.search(message):
            return FollowUpResolution(
                intent="find_community",
                action="alternate_community",
                effective_message=_alternate_community_message(context),
                effective_community_id=community_id,
            )

    if context.assistant_response and _SIMPLIFY_RE.search(message):
        return FollowUpResolution(
            intent=previous_intent if previous_intent != "unknown" else "unknown",
            action="simplify_response",
            effective_message=message,
            effective_community_id=community_id,
        )

    return None


def requires_search_memory_follow_up(message: str | None) -> bool:
    cleaned = _clean(message)
    if not cleaned:
        return False

    # Without conversation memory, only messages that refer back to earlier results
    # qualify. A fresh question that merely names a condition ("I was just diagnosed
    # with diabetes...") is not a follow-up and must reach intent/use-case detection.
    return bool(
        _SUMMARIZE_SEARCH_RE.search(cleaned)
        or _EXPLAIN_RESULTS_RE.search(cleaned)
        or _SEARCH_RELATED_RE.search(cleaned)
        or _MORE_FOLLOW_UP_RE.search(cleaned)
        or _COMMUNITY_REFINEMENT_ONLY_RE.match(cleaned)
    )


def _is_rewrite_follow_up(message: str) -> bool:
    return bool(
        _REWRITE_RE.search(message)
        or _SHORTER_RE.search(message)
        or _ANONYMOUS_RE.search(message)
        or _TONE_RE.search(message)
        or _TITLE_RE.search(message)
        or _SIMPLIFY_RE.search(message)
        or _REWRITE_SAFETY_FOLLOWUP_RE.search(message)
    )


def _search_query_from_context(context: ConversationTurnContext, message: str) -> str:
    previous = _clean(_structured_search_query(context) or context.user_message)
    current = _clean(message)
    if not previous:
        return current

    extracted_community = _extract_community_id(current)
    if extracted_community:
        return previous

    if _MORE_SEARCH_RE.search(current):
        return previous

    return f"{previous} {current}".strip()


def _structured_search_query(context: ConversationTurnContext) -> str | None:
    if not context.structured_context or not context.structured_context.search:
        return None
    return context.structured_context.search.last_query


def _alternate_community_message(context: ConversationTurnContext) -> str:
    previous = _clean(context.user_message)
    if not previous:
        return "Suggest another PeerLiv community for this health concern."

    return f"{previous}\n\nSuggest a different PeerLiv community if another one may fit."


def _extract_community_id(message: str) -> str | None:
    lowered = message.lower()
    for phrase, community_id in _COMMUNITY_ALIASES.items():
        if phrase in lowered:
            return community_id

    match = _COMMUNITY_FILTER_RE.search(lowered)
    if not match:
        return None

    raw = match.group(1) or match.group(2) or ""
    raw = re.sub(r"\b(posts?|threads?|discussions?|community|category|please|now)\b", " ", raw)
    raw = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return raw or None


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()
