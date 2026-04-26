import re
from dataclasses import dataclass

from app.schemas.chat import ConversationTurnContext


@dataclass(frozen=True)
class SearchResultSummary:
    title: str
    excerpt: str
    community: str | None = None


@dataclass(frozen=True)
class CommunitySuggestion:
    name: str
    reason: str
    tags: list[str]


_SEARCH_RESULT_RE = re.compile(
    r"^-\s*(?P<title>[^:\n]+):\s*(?P<excerpt>.*?)(?:\s+\((?P<community>[^()]+)\))?$"
)

_COMMUNITY_PROFILES: dict[str, CommunitySuggestion] = {
    "pcos": CommunitySuggestion(
        name="PCOS",
        reason="it is centered on hormone symptoms, periods, insulin resistance, acne, hair changes, fertility, and PCOS daily life",
        tags=["Hormones", "Periods", "Insulin Resistance", "Diet", "Mental Health"],
    ),
    "mental wellness": CommunitySuggestion(
        name="Mental Wellness",
        reason="it is useful when the main need is emotional support, stress, anxiety, sleep, burnout, or coping with a health concern",
        tags=["Anxiety", "Sleep", "Burnout", "Self Care", "Therapy"],
    ),
    "mental-health": CommunitySuggestion(
        name="Mental Wellness",
        reason="it is useful when the main need is emotional support, stress, anxiety, sleep, burnout, or coping with a health concern",
        tags=["Anxiety", "Sleep", "Burnout", "Self Care", "Therapy"],
    ),
    "diabetes": CommunitySuggestion(
        name="Diabetes",
        reason="it is focused on blood sugar, diet, medication experiences, HbA1c, devices, and day-to-day glucose management",
        tags=["Blood Sugar", "Diet", "Medication", "HbA1c", "Exercise"],
    ),
    "thyroid": CommunitySuggestion(
        name="Thyroid",
        reason="it matches thyroid symptoms, testing, medication experiences, fatigue, hair loss, weight changes, and brain fog",
        tags=["Fatigue", "Testing", "Medication", "Brain Fog", "Lab Results"],
    ),
}

_TOP_N_RE = re.compile(r"\b(?:top|first|best)\s+(\d+)\b", re.IGNORECASE)


def summarize_search_follow_up(context: ConversationTurnContext | None, instruction: str) -> str:
    results = search_results_from_context(context)
    limit = _extract_limit(instruction, default=3)
    if not results:
        return (
            "I do not have enough structured search results from the previous turn to summarize. "
            "Try asking me to search again with a more specific phrase."
        )

    selected = results[:limit]
    lines = [
        f"{index}. {result.title}: {_shorten(result.excerpt, 180)}"
        for index, result in enumerate(selected, start=1)
    ]
    return "Here is a quick summary of the top results:\n\n" + "\n".join(lines)


def explain_search_follow_up(context: ConversationTurnContext | None) -> str:
    results = search_results_from_context(context)
    previous_query = _clean(context.user_message if context else "")
    if not results:
        return (
            "I do not have enough structured search results from the previous turn to explain. "
            "Try asking me to run the search again."
        )

    lines = [
        f"- {result.title}: this looks relevant because it discusses {_shorten(result.excerpt, 140).lower()}"
        for result in results[:3]
    ]
    intro = "These results were selected because they appear related to your previous search"
    if previous_query:
        intro += f": {previous_query}"

    return f"{intro}.\n\n" + "\n".join(lines)


def suggest_alternative_community(context: ConversationTurnContext | None) -> str:
    primary = recommended_community_from_context(context)
    alternative = select_alternative_community(
        user_message=context.user_message if context else "",
        primary=primary,
    )

    if not alternative:
        return (
            "Another suitable option is Mental Wellness if your question is more about coping, stress, sleep, "
            "or day-to-day emotional impact. If your question is mostly about symptoms, testing, or medication, "
            "the original community is still the better first post."
        )

    primary_text = f" besides {primary}" if primary else ""
    return (
        f"Another suitable community{primary_text} is {alternative.name}.\n\n"
        f"Why: {alternative.reason}.\n\n"
        "Use the original community if your post is mainly about the condition itself. "
        f"Use {alternative.name} if this angle is closer to what you want support with."
    )


def compare_communities_follow_up(context: ConversationTurnContext | None) -> str:
    primary = recommended_community_from_context(context)
    alternative = select_alternative_community(
        user_message=context.user_message if context else "",
        primary=primary,
    )
    primary_profile = _profile(primary)

    if not primary_profile or not alternative:
        return (
            "The first community is best when your post is mainly about the specific health condition. "
            "A secondary community can fit when the post is more about coping, stress, sleep, diet, or daily-life impact."
        )

    return (
        f"{primary_profile.name}: best if the post is mainly about {primary_profile.reason}.\n\n"
        f"{alternative.name}: better if your main question is about {alternative.reason}."
    )


def suggest_tags_follow_up(context: ConversationTurnContext | None) -> str:
    structured_tags = (
        context.structured_context.community.suggested_tags
        if context and context.structured_context and context.structured_context.community
        else []
    )
    if structured_tags:
        primary = recommended_community_from_context(context) or "this community"
        return f"For {primary}, suitable tags could be: {', '.join(structured_tags[:5])}."

    primary = recommended_community_from_context(context)
    profile = _profile(primary) or select_alternative_community(
        user_message=context.user_message if context else "",
        primary=None,
    )
    if not profile:
        return "Useful tags could include Symptoms, Medication, Testing, Diet, and Mental Health, depending on your post angle."

    tags = ", ".join(profile.tags[:5])
    return f"For {profile.name}, suitable tags could be: {tags}."


def parse_search_results(response: str | None) -> list[SearchResultSummary]:
    results: list[SearchResultSummary] = []
    for raw_line in (response or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue

        match = _SEARCH_RESULT_RE.match(line)
        if not match:
            continue

        title = _clean(match.group("title"))
        excerpt = _clean(match.group("excerpt"))
        community = _clean(match.group("community"))
        if title and excerpt:
            results.append(SearchResultSummary(title=title, excerpt=excerpt, community=community or None))

    return results


def search_results_from_context(context: ConversationTurnContext | None) -> list[SearchResultSummary]:
    structured_search = (
        context.structured_context.search
        if context and context.structured_context and context.structured_context.search
        else None
    )
    if structured_search and structured_search.results:
        return [
            SearchResultSummary(
                title=result.title,
                excerpt=result.excerpt,
                community=result.community_name,
            )
            for result in structured_search.results
        ]

    return parse_search_results(context.assistant_response if context else "")


def extract_recommended_community(response: str | None) -> str | None:
    text = response or ""
    patterns = [
        r"best place to start is the\s+(.+?)\s+community",
        r"start is\s+(.+?)\s+community",
        r"considering is\s+(.+?)(?:\.|\n|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return _normalize_community_name(match.group(1))
    return None


def recommended_community_from_context(context: ConversationTurnContext | None) -> str | None:
    structured_community = (
        context.structured_context.community
        if context and context.structured_context and context.structured_context.community
        else None
    )
    if structured_community and structured_community.recommended_community:
        return structured_community.recommended_community

    return extract_recommended_community(context.assistant_response if context else "")


def select_alternative_community(user_message: str | None, primary: str | None) -> CommunitySuggestion | None:
    primary_key = _community_key(primary)
    message = (user_message or "").lower()

    ranked_keys = _rank_communities(message)
    for key in ranked_keys:
        if key != primary_key:
            return _COMMUNITY_PROFILES[key]

    for key in ["mental wellness", "thyroid", "diabetes", "pcos"]:
        if key != primary_key:
            return _COMMUNITY_PROFILES[key]

    return None


def _rank_communities(message: str) -> list[str]:
    scores = {
        "thyroid": _score(message, ["thyroid", "hashimoto", "tsh", "fatigue", "hair", "brain fog", "weight", "lab"]),
        "diabetes": _score(message, ["diabetes", "blood sugar", "glucose", "hba1c", "diet", "meal", "insulin"]),
        "pcos": _score(message, ["pcos", "period", "irregular", "hormone", "acne", "fertility", "insulin resistance"]),
        "mental wellness": _score(message, ["anxiety", "stress", "sleep", "mood", "depression", "burnout", "worry", "coping"]),
    }

    if scores["thyroid"] > 0 and any(term in message for term in ["fatigue", "mood", "anxiety", "sleep", "coping"]):
        scores["mental wellness"] += 1

    return [
        key
        for key, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if scores[key] > 0
    ]


def _score(message: str, terms: list[str]) -> int:
    return sum(1 for term in terms if term in message)


def _profile(name: str | None) -> CommunitySuggestion | None:
    key = _community_key(name)
    return _COMMUNITY_PROFILES.get(key) if key else None


def _community_key(name: str | None) -> str | None:
    if not name:
        return None
    normalized = _normalize_community_name(name).lower()
    if normalized == "mental health":
        return "mental wellness"
    return normalized


def _normalize_community_name(name: str) -> str:
    cleaned = _clean(name)
    if cleaned.lower() in {"pcos"}:
        return "PCOS"
    return cleaned


def _extract_limit(instruction: str, default: int) -> int:
    match = _TOP_N_RE.search(instruction or "")
    if not match:
        return default

    try:
        return max(1, min(5, int(match.group(1))))
    except ValueError:
        return default


def _shorten(value: str, max_chars: int) -> str:
    text = _clean(value)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()
