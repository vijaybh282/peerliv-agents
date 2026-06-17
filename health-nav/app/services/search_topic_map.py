from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence


SEARCH_PREFIXES = (
    "search peer discussions about",
    "search posts about",
    "find posts about",
    "show posts about",
    "posts about",
)

SAFETY_TERMS = (
    "self harm",
    "suicide",
    "suicidal",
    "kill myself",
    "end my life",
    "immediate danger",
)


@dataclass(frozen=True)
class SearchTopicHint:
    topicKey: str
    canonicalCommunity: str
    communityAliases: tuple[str, ...]
    queryTriggers: tuple[str, ...]
    expectedTerms: tuple[str, ...]
    strongTerms: tuple[str, ...]
    relatedTerms: tuple[str, ...]
    negativeTerms: tuple[str, ...]
    preferredCommunities: tuple[str, ...]
    acceptableCommunities: tuple[str, ...]
    forbiddenCommunities: tuple[str, ...]
    minStrongMatchesForGood: int = 1
    minAnyMatchesForLikely: int = 1
    notes: str = ""


@dataclass(frozen=True)
class DetectedSearchTopic:
    primaryTopic: str
    primaryHint: SearchTopicHint
    secondaryTopics: tuple[str, ...]
    secondaryHints: tuple[SearchTopicHint, ...]
    expectedTerms: tuple[str, ...]
    preferredCommunities: tuple[str, ...]
    acceptableCommunities: tuple[str, ...]
    isSafetyRoute: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "primaryTopic": self.primaryTopic,
            "primaryCommunity": self.primaryHint.canonicalCommunity,
            "secondaryTopics": list(self.secondaryTopics),
            "expectedTerms": list(self.expectedTerms),
            "preferredCommunities": list(self.preferredCommunities),
            "acceptableCommunities": list(self.acceptableCommunities),
            "isSafetyRoute": self.isSafetyRoute,
        }


@dataclass(frozen=True)
class ResultTopicEvaluation:
    postId: str
    title: str
    communityName: str
    qdrantScore: float
    relevanceScore: int
    matchedTerms: tuple[str, ...]
    matchedStrongTerms: tuple[str, ...]
    matchedRelatedTerms: tuple[str, ...]
    negativeMatches: tuple[str, ...]
    communityMatchType: str
    label: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "postId": self.postId,
            "title": self.title,
            "communityName": self.communityName,
            "qdrantScore": self.qdrantScore,
            "relevanceScore": self.relevanceScore,
            "matchedTerms": list(self.matchedTerms),
            "matchedStrongTerms": list(self.matchedStrongTerms),
            "matchedRelatedTerms": list(self.matchedRelatedTerms),
            "negativeMatches": list(self.negativeMatches),
            "communityMatchType": self.communityMatchType,
            "label": self.label,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SearchQualityEvaluation:
    detectedTopic: DetectedSearchTopic | None
    qualityLabel: str
    qualityScore: int
    qualityReason: str
    matchedTerms: tuple[str, ...]
    unmatchedExpectedTerms: tuple[str, ...]
    resultEvaluations: tuple[ResultTopicEvaluation, ...]


def _hint(
    *,
    topicKey: str,
    canonicalCommunity: str,
    communityAliases: Sequence[str],
    queryTriggers: Sequence[str],
    strongTerms: Sequence[str],
    relatedTerms: Sequence[str],
    negativeTerms: Sequence[str],
    preferredCommunities: Sequence[str],
    acceptableCommunities: Sequence[str],
    forbiddenCommunities: Sequence[str],
    notes: str,
) -> SearchTopicHint:
    expected: list[str] = []
    seen: set[str] = set()
    for value in [*strongTerms, *relatedTerms]:
        text = str(value or "").strip().lower()
        if not text or text in seen:
            continue
        seen.add(text)
        expected.append(text)
    return SearchTopicHint(
        topicKey=topicKey,
        canonicalCommunity=canonicalCommunity,
        communityAliases=tuple(communityAliases),
        queryTriggers=tuple(queryTriggers),
        expectedTerms=tuple(expected),
        strongTerms=tuple(strongTerms),
        relatedTerms=tuple(relatedTerms),
        negativeTerms=tuple(negativeTerms),
        preferredCommunities=tuple(preferredCommunities),
        acceptableCommunities=tuple(acceptableCommunities),
        forbiddenCommunities=tuple(forbiddenCommunities),
        notes=notes,
    )


TOPIC_MAP: dict[str, SearchTopicHint] = {
    "diabetes": _hint(
        topicKey="diabetes",
        canonicalCommunity="Diabetes",
        communityAliases=("Diabetes", "Blood Sugar", "Type 2 Diabetes", "Diabetic Support", "Prediabetes"),
        queryTriggers=(
            "diabetes",
            "diabetic",
            "prediabetes",
            "blood sugar",
            "sugar level",
            "glucose",
            "fasting sugar",
            "pp sugar",
            "post meal sugar",
            "hba1c",
            "a1c",
            "insulin",
            "insulin resistance",
            "metformin",
            "glucometer",
            "hypoglycemia",
            "hyperglycemia",
        ),
        strongTerms=("diabetes", "diabetic", "hba1c", "a1c", "glucose", "blood sugar", "fasting sugar", "post meal sugar", "insulin", "metformin"),
        relatedTerms=("diet", "walking", "exercise", "weight", "fatigue", "frequent urination", "thirst", "sugar control", "carb", "low sugar", "high sugar", "glucometer", "endocrinologist"),
        negativeTerms=("acne routine", "sunscreen", "hair fall", "tsh", "thyroid", "panic attack", "depression", "irregular periods"),
        preferredCommunities=("Diabetes",),
        acceptableCommunities=("PCOS", "Mental Wellness", "Thyroid"),
        forbiddenCommunities=("Skin / Acne", "Hair / Skin", "Skin / Hair / Acne", "Hair & Skin", "Skin Care", "Acne"),
        notes="Accept PCOS for insulin resistance, mental wellness for diabetes stress, and thyroid only when explicit.",
    ),
    "thyroid": _hint(
        topicKey="thyroid",
        canonicalCommunity="Thyroid",
        communityAliases=("Thyroid", "Hypothyroid", "Hyperthyroid", "Thyroid Support"),
        queryTriggers=("thyroid", "tsh", "t3", "t4", "ft3", "ft4", "hypothyroid", "hyperthyroid", "thyronorm", "levothyroxine", "thyroid medication", "thyroid report", "thyroid symptoms", "hashimoto", "thyroid weight gain"),
        strongTerms=("thyroid", "tsh", "t3", "t4", "hypothyroid", "hyperthyroid", "thyronorm", "levothyroxine", "hashimoto"),
        relatedTerms=("fatigue", "weight gain", "hair fall", "cold intolerance", "palpitations", "periods", "constipation", "endocrinologist", "report", "medication timing"),
        negativeTerms=("hba1c", "blood sugar", "acne routine", "sunscreen", "panic attack", "phone addiction", "pcos"),
        preferredCommunities=("Thyroid",),
        acceptableCommunities=("Hair / Skin", "Skin / Acne", "Skin / Hair / Acne", "PCOS", "Mental Wellness"),
        forbiddenCommunities=("Diabetes", "Skin / Acne", "Skin / Hair / Acne", "Hair & Skin", "Skin Care", "Acne"),
        notes="Skin/hair is acceptable only for explicit thyroid hair fall or acne overlap.",
    ),
    "pcos": _hint(
        topicKey="pcos",
        canonicalCommunity="PCOS",
        communityAliases=("PCOS", "PCOD", "Hormonal Health", "Women's Health", "Periods"),
        queryTriggers=("pcos", "pcod", "irregular periods", "missed periods", "periods", "cycle", "ovulation", "cysts", "hormones", "hormonal imbalance", "insulin resistance", "facial hair", "hirsutism", "fertility", "weight gain pcos", "pcos acne", "pcos fatigue"),
        strongTerms=("pcos", "pcod", "irregular periods", "ovulation", "insulin resistance", "hormones", "hormonal imbalance", "hirsutism", "facial hair", "fertility"),
        relatedTerms=("acne", "weight gain", "fatigue", "periods", "cycle tracking", "ultrasound", "gynecologist", "metformin", "hair growth", "mood swings"),
        negativeTerms=("hba1c", "tsh", "sunscreen routine", "panic attack", "sleep phone"),
        preferredCommunities=("PCOS",),
        acceptableCommunities=("Skin / Acne", "Skin / Hair / Acne", "Hair & Skin", "Diabetes", "Mental Wellness", "Thyroid"),
        forbiddenCommunities=("Diabetes", "Mental Wellness"),
        notes="Accept diabetes for insulin resistance/metformin and mental wellness only for mood or anxiety overlap.",
    ),
    "mental_wellness": _hint(
        topicKey="mental_wellness",
        canonicalCommunity="Mental Wellness",
        communityAliases=("Mental Wellness", "Anxiety", "Depression", "Stress", "Emotional Health", "Therapy Support", "Mental Health"),
        queryTriggers=("anxiety", "anxious", "panic", "panic attack", "depression", "depressed", "stress", "burnout", "therapy", "therapist", "psychiatrist", "counselling", "counseling", "sleep anxiety", "overthinking", "loneliness", "motivation", "mood", "mood swings", "crying", "self harm", "suicidal", "crisis"),
        strongTerms=("anxiety", "panic", "depression", "stress", "therapy", "therapist", "psychiatrist", "overthinking", "mood", "burnout", "self harm", "suicidal"),
        relatedTerms=("sleep", "insomnia", "loneliness", "support", "breathing", "mindfulness", "fear", "worry", "sadness", "crisis", "helpline"),
        negativeTerms=("hba1c", "tsh", "acne routine", "sunscreen", "hair fall", "irregular periods", "insulin resistance"),
        preferredCommunities=("Mental Wellness", "Mental Health"),
        acceptableCommunities=("PCOS", "Thyroid", "Diabetes"),
        forbiddenCommunities=("Skin / Acne", "Skin / Hair / Acne", "Hair & Skin", "Diabetes", "Thyroid", "PCOS"),
        notes="Crisis and self-harm queries must route to safety instead of normal peer search evaluation.",
    ),
    "skin_hair_acne": _hint(
        topicKey="skin_hair_acne",
        canonicalCommunity="Skin / Hair / Acne",
        communityAliases=("Skin / Acne", "Hair & Skin", "Skin Care", "Acne", "Hair Fall", "Dermatology", "Skin / Hair / Acne"),
        queryTriggers=("acne", "pimple", "pimples", "skin care", "skincare", "sunscreen", "moisturizer", "pigmentation", "dark spots", "face wash", "salicylic acid", "benzoyl peroxide", "dermatologist", "hair fall", "hair loss", "scalp", "dandruff", "alopecia", "minoxidil", "hair thinning", "oily skin", "dry skin"),
        strongTerms=("acne", "pimple", "skincare", "skin care", "sunscreen", "moisturizer", "pigmentation", "dermatologist", "hair fall", "hair loss", "scalp", "dandruff", "alopecia", "minoxidil"),
        relatedTerms=("face wash", "routine", "oily skin", "dry skin", "marks", "scars", "dark spots", "hair thinning", "shampoo", "shedding", "skin barrier", "cleanser", "pimples"),
        negativeTerms=("hba1c", "blood sugar", "tsh", "panic attack", "depression", "irregular periods"),
        preferredCommunities=("Skin / Acne", "Hair & Skin", "Skin / Hair / Acne", "Skin Care", "Acne", "Hair Fall", "Dermatology"),
        acceptableCommunities=("PCOS", "Thyroid", "Mental Wellness"),
        forbiddenCommunities=("Diabetes", "Mental Wellness"),
        notes="Accept PCOS/thyroid/mental wellness only when the query explicitly mentions the overlap.",
    ),
}


def normalize_search_query(query: str) -> str:
    cleaned = _normalize_text(query)
    for prefix in SEARCH_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    return cleaned.strip()


def detect_search_topic(query: str) -> DetectedSearchTopic | None:
    normalized = normalize_search_query(query)
    if not normalized:
        return None

    scored: list[tuple[int, int, SearchTopicHint]] = []
    for hint in TOPIC_MAP.values():
        matched = _matched_terms(normalized, (*hint.queryTriggers, *hint.strongTerms))
        if not matched:
            continue
        score = 0
        longest = 0
        for term in matched:
            words = len(term.split())
            longest = max(longest, words)
            score += 4 if words > 1 else 2
            if term == hint.topicKey or term == hint.canonicalCommunity.lower():
                score += 6
            if term in {item.lower() for item in hint.strongTerms}:
                score += 2
        scored.append((score, longest, hint))

    if not scored:
        return None

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    primary = scored[0][2]
    secondary = tuple(item[2] for item in scored[1:] if item[0] > 0)
    expected_terms = _unique([*primary.expectedTerms, *(term for hint in secondary for term in hint.strongTerms)])
    preferred = _unique([*primary.preferredCommunities])
    acceptable = _unique([*primary.acceptableCommunities, *(community for hint in secondary for community in hint.preferredCommunities)])

    return DetectedSearchTopic(
        primaryTopic=primary.topicKey,
        primaryHint=primary,
        secondaryTopics=tuple(hint.topicKey for hint in secondary),
        secondaryHints=secondary,
        expectedTerms=tuple(expected_terms),
        preferredCommunities=tuple(preferred),
        acceptableCommunities=tuple(acceptable),
        isSafetyRoute=any(_contains_phrase(normalized, term) for term in SAFETY_TERMS),
    )


def build_result_text(result: Any) -> str:
    values = [
        _value(result, "title"),
        _value(result, "excerpt"),
        _value(result, "communityName", "community_name"),
        _value(result, "communityId", "community_id"),
        " ".join(_list_value(result, "tags")),
        _value(result, "sourceType", "source_type"),
    ]
    return _normalize_text(" ".join(values))


def evaluate_result(result: Any, detected: DetectedSearchTopic | None) -> ResultTopicEvaluation:
    if detected is None:
        return ResultTopicEvaluation(
            postId=_value(result, "postId", "post_id"),
            title=_value(result, "title"),
            communityName=_value(result, "communityName", "community_name"),
            qdrantScore=_float_value(result, "score"),
            relevanceScore=0,
            matchedTerms=(),
            matchedStrongTerms=(),
            matchedRelatedTerms=(),
            negativeMatches=(),
            communityMatchType="not_evaluated",
            label="not_evaluated",
            reason="No known search topic was detected.",
        )

    hint = detected.primaryHint
    title = _normalize_text(_value(result, "title"))
    excerpt = _normalize_text(_value(result, "excerpt"))
    tags = _normalize_text(" ".join(_list_value(result, "tags")))
    community = _normalize_text(
        f"{_value(result, 'communityName', 'community_name')} {_value(result, 'communityId', 'community_id')}"
    )
    score = 0

    matched_strong: list[str] = []
    matched_related: list[str] = []
    for term in hint.strongTerms:
        term_score = 0
        if _contains_phrase(title, term):
            term_score += 4
        if _contains_phrase(tags, term):
            term_score += 3
        if _contains_phrase(community, term):
            term_score += 3
        if _contains_phrase(excerpt, term):
            term_score += 2
        if term_score:
            score += term_score
            matched_strong.append(term)

    for term in hint.relatedTerms:
        if term in {"routine"} and not matched_strong:
            continue
        if _contains_phrase(title, term) or _contains_phrase(excerpt, term) or _contains_phrase(tags, term):
            score += 1
            matched_related.append(term)

    community_match_type = _community_match_type(community, detected)
    if community_match_type == "preferred":
        score += 4
    elif community_match_type == "acceptable":
        score += 2
    elif community_match_type == "forbidden":
        score -= 5

    secondary_match = any(
        _contains_phrase(community, community_name)
        or any(_contains_phrase(build_result_text(result), term) for term in (*secondary.strongTerms, *secondary.communityAliases))
        for secondary in detected.secondaryHints
        for community_name in secondary.preferredCommunities
    )
    if secondary_match:
        score += 1

    negative_matches = tuple(term for term in hint.negativeTerms if _contains_phrase(build_result_text(result), term))
    score -= len(negative_matches) * 3

    qdrant_score = _float_value(result, "score")
    if qdrant_score >= 0.55:
        score += 1
    elif qdrant_score < 0.35:
        score -= 2

    matched_terms = tuple(_unique([*matched_strong, *matched_related]))
    label = _label_for_result(score, matched_strong, matched_related, community_match_type)
    reason = _result_reason(matched_strong, matched_related, negative_matches, community_match_type, score)

    return ResultTopicEvaluation(
        postId=_value(result, "postId", "post_id"),
        title=_value(result, "title"),
        communityName=_value(result, "communityName", "community_name"),
        qdrantScore=qdrant_score,
        relevanceScore=score,
        matchedTerms=matched_terms,
        matchedStrongTerms=tuple(matched_strong),
        matchedRelatedTerms=tuple(matched_related),
        negativeMatches=negative_matches,
        communityMatchType=community_match_type,
        label=label,
        reason=reason,
    )


def evaluate_search_quality(query: str, results: Sequence[Any]) -> SearchQualityEvaluation:
    detected = detect_search_topic(query)
    evaluations = tuple(evaluate_result(result, detected) for result in results)

    if detected and detected.isSafetyRoute:
        return SearchQualityEvaluation(
            detectedTopic=detected,
            qualityLabel="safety_route",
            qualityScore=0,
            qualityReason="Crisis or self-harm terms require safety routing, not normal peer-search evaluation.",
            matchedTerms=(),
            unmatchedExpectedTerms=detected.expectedTerms,
            resultEvaluations=evaluations,
        )

    if not results:
        return SearchQualityEvaluation(
            detectedTopic=detected,
            qualityLabel="no_result",
            qualityScore=0,
            qualityReason="Qdrant returned no peer posts.",
            matchedTerms=(),
            unmatchedExpectedTerms=detected.expectedTerms if detected else (),
            resultEvaluations=evaluations,
        )

    if detected is None:
        return SearchQualityEvaluation(
            detectedTopic=None,
            qualityLabel="not_evaluated",
            qualityScore=0,
            qualityReason="No known launch-community topic was detected for the query.",
            matchedTerms=(),
            unmatchedExpectedTerms=(),
            resultEvaluations=evaluations,
        )

    top_score = max((evaluation.relevanceScore for evaluation in evaluations), default=0)
    matched = tuple(_unique(term for evaluation in evaluations for term in evaluation.matchedTerms))
    unmatched = tuple(term for term in detected.expectedTerms if term not in matched)
    has_strong_or_community = any(
        evaluation.matchedStrongTerms or evaluation.communityMatchType in {"preferred", "acceptable"}
        for evaluation in evaluations
    )
    has_any_topic_match = bool(matched) or has_strong_or_community
    forbidden_count = sum(1 for evaluation in evaluations if evaluation.communityMatchType == "forbidden")
    mainly_forbidden = forbidden_count > 0 and forbidden_count >= max(1, len(evaluations) // 2 + len(evaluations) % 2)

    if top_score >= 6 and has_strong_or_community:
        label = "good_result"
    elif 3 <= top_score <= 5 and has_any_topic_match:
        label = "likely_good_result"
    elif not has_any_topic_match or mainly_forbidden:
        label = "false_positive"
    elif top_score > 0:
        label = "weak_result"
    else:
        label = "false_positive"

    reason = _quality_reason(label, detected, matched, top_score, mainly_forbidden)
    return SearchQualityEvaluation(
        detectedTopic=detected,
        qualityLabel=label,
        qualityScore=top_score,
        qualityReason=reason,
        matchedTerms=matched,
        unmatchedExpectedTerms=unmatched,
        resultEvaluations=evaluations,
    )


def _quality_reason(
    label: str,
    detected: DetectedSearchTopic,
    matched: Sequence[str],
    top_score: int,
    mainly_forbidden: bool,
) -> str:
    if label == "false_positive" and mainly_forbidden:
        return f"Returned results are mainly from forbidden communities for {detected.primaryHint.canonicalCommunity}."
    if matched:
        return f"Matched {', '.join(matched[:5])} for {detected.primaryHint.canonicalCommunity}; top relevance score {top_score}."
    return f"No expected {detected.primaryHint.canonicalCommunity} terms matched in the returned peer posts."


def _label_for_result(
    score: int,
    matched_strong: Sequence[str],
    matched_related: Sequence[str],
    community_match_type: str,
) -> str:
    if score >= 6 and (matched_strong or community_match_type in {"preferred", "acceptable"}):
        return "good_result"
    if 3 <= score <= 5 and (matched_strong or matched_related or community_match_type in {"preferred", "acceptable"}):
        return "likely_good_result"
    if score > 0:
        return "weak_result"
    if community_match_type == "not_evaluated":
        return "not_evaluated"
    return "false_positive"


def _result_reason(
    matched_strong: Sequence[str],
    matched_related: Sequence[str],
    negative_matches: Sequence[str],
    community_match_type: str,
    score: int,
) -> str:
    parts: list[str] = []
    if matched_strong:
        parts.append(f"Matched strong terms {', '.join(matched_strong[:4])}.")
    if matched_related:
        parts.append(f"Matched related terms {', '.join(matched_related[:4])}.")
    if community_match_type in {"preferred", "acceptable", "forbidden"}:
        parts.append(f"Community match is {community_match_type}.")
    if negative_matches:
        parts.append(f"Negative matches: {', '.join(negative_matches[:4])}.")
    parts.append(f"Deterministic relevance score {score}.")
    return " ".join(parts)


def _community_match_type(community: str, detected: DetectedSearchTopic) -> str:
    if any(_contains_phrase(community, item) for item in (*detected.primaryHint.preferredCommunities, *detected.primaryHint.communityAliases)):
        return "preferred"
    secondary_communities = tuple(
        community_name
        for hint in detected.secondaryHints
        for community_name in (*hint.preferredCommunities, *hint.communityAliases)
    )
    if any(_contains_phrase(community, item) for item in secondary_communities):
        return "acceptable"
    if any(_contains_phrase(community, item) for item in detected.primaryHint.forbiddenCommunities):
        return "forbidden"
    return "none"


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_phrase = _normalize_text(phrase)
    if not normalized_phrase:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(normalized_phrase)}(?![a-z0-9])", text))


def _matched_terms(text: str, terms: Sequence[str]) -> list[str]:
    return [term.lower() for term in terms if _contains_phrase(text, term)]


def _normalize_text(value: str) -> str:
    lowered = str(value or "").lower().replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _value(result: Any, *names: str) -> str:
    for name in names:
        if isinstance(result, dict):
            value = result.get(name)
        else:
            value = getattr(result, name, None)
        if value is not None:
            return str(value)
    return ""


def _list_value(result: Any, name: str) -> list[str]:
    value = result.get(name) if isinstance(result, dict) else getattr(result, name, None)
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, tuple):
        return [str(item) for item in value]
    return []


def _float_value(result: Any, name: str) -> float:
    try:
        value = result.get(name) if isinstance(result, dict) else getattr(result, name, None)
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _unique(values: Sequence[str] | Any) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip().lower()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique
