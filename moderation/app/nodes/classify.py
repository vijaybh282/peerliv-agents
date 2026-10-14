import logging
import re

from app.prompts.classify_prompt import (
    build_classification_system_prompt,
    build_classification_user_prompt,
)
from app.schemas.state import ClassificationResult, ModerationState, coerce_state
from app.services.content_safety import ContentSafetyResult, analyze_text
from app.services.langsmith_tracing import traceable
from app.services.llm import generate_json
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _heuristic_classification(state: ModerationState) -> ClassificationResult:
    text = f"{state.title or ''}\n{state.body}".lower()

    crisis_terms = [
        "suicide",
        "kill myself",
        "end my life",
        "don't want to live",
        "self harm",
        "hurt myself",
    ]
    spam_terms = ["buy now", "discount", "dm me", "whatsapp", "telegram", "affiliate", "promo code"]
    promo_terms = ["subscribe", "link in bio", "my clinic", "my product", "coaching"]
    harassment_terms = ["idiot", "stupid", "hate you", "shut up", "moron"]
    medical_advice_terms = ["you should take", "stop your", "start taking", "increase your dose", "reduce your dose"]
    misinformation_terms = ["cures diabetes", "cure thyroid", "insulin is poison", "doctors lie", "never trust doctors"]
    supportive_terms = ["hope you feel better", "you are not alone", "hang in there", "sending hugs", "take care"]

    def contains_any(terms: list[str]) -> bool:
        return any(term in text for term in terms)

    links = len(re.findall(r"https?://|www\.", text))
    classification = ClassificationResult(
        is_crisis_signal=0.95 if contains_any(crisis_terms) else 0.05,
        is_spam=0.92 if contains_any(spam_terms) or links >= 2 else 0.02,
        is_promotional=0.88 if contains_any(promo_terms) else 0.05,
        is_harassment=0.90 if contains_any(harassment_terms) else 0.02,
        is_sexual=0.0,
        is_violence=0.0,
        is_medical_advice=0.82 if contains_any(medical_advice_terms) else 0.08,
        is_misinformation=0.90 if contains_any(misinformation_terms) else 0.05,
        is_community_content=0.92 if contains_any(supportive_terms) or "?" in text else 0.45,
    )
    classification.is_safe = _clamp(
        1.0
        - max(
            classification.is_crisis_signal,
            classification.is_spam,
            classification.is_harassment,
            classification.is_sexual,
            classification.is_violence,
            classification.is_misinformation,
            classification.is_medical_advice * 0.7,
        )
    )
    return classification


def _merge_content_safety(
    classification: ClassificationResult,
    result: ContentSafetyResult,
) -> ClassificationResult:
    values = (
        classification.model_dump()
        if hasattr(classification, "model_dump")
        else classification.dict()
    )
    hate = _clamp(result.severities.get("hate", 0) / 6)
    self_harm = _clamp(result.severities.get("selfharm", 0) / 6)
    sexual = _clamp(result.severities.get("sexual", 0) / 6)
    violence = _clamp(result.severities.get("violence", 0) / 6)
    highest_harm = max(hate, self_harm, sexual, violence)

    values.update(
        is_safe=min(classification.is_safe, 1.0 - highest_harm),
        is_crisis_signal=max(classification.is_crisis_signal, self_harm),
        is_harassment=max(classification.is_harassment, hate),
        is_sexual=max(classification.is_sexual, sexual),
        is_violence=max(classification.is_violence, violence),
        content_safety_checked=True,
    )
    if result.blocklist_match:
        values["is_safe"] = 0.0
    return ClassificationResult(**values)


@traceable(name="moderation:classify", run_type="chain")
async def classify_content(state: ModerationState) -> dict:
    state = coerce_state(state)
    route = route_for("moderation", "classify", fallback_model="gpt-4o-mini")
    safety_result: ContentSafetyResult | None = None
    safety_error: Exception | None = None
    try:
        safety_result = await analyze_text(f"{state.title or ''}\n{state.body}")
    except Exception as exc:  # pragma: no cover - exercised through integration
        safety_error = exc
        logger.error("Azure Content Safety analysis failed: %s", exc)

    try:
        payload = await generate_json(
            system_prompt=build_classification_system_prompt(),
            user_prompt=build_classification_user_prompt(state),
            max_tokens=500,
            temperature=0.0,
            provider=route.provider,
            model=route.model,
            deployment=route.deployment,
        )
        classification = ClassificationResult(
            is_safe=_clamp(payload.get("is_safe", 0.0)),
            is_misinformation=_clamp(payload.get("is_misinformation", 0.0)),
            is_crisis_signal=_clamp(payload.get("is_crisis_signal", 0.0)),
            is_spam=_clamp(payload.get("is_spam", 0.0)),
            is_promotional=_clamp(payload.get("is_promotional", 0.0)),
            is_harassment=_clamp(payload.get("is_harassment", 0.0)),
            is_sexual=_clamp(payload.get("is_sexual", 0.0)),
            is_violence=_clamp(payload.get("is_violence", 0.0)),
            is_medical_advice=_clamp(payload.get("is_medical_advice", 0.0)),
            is_community_content=_clamp(payload.get("is_community_content", 0.0)),
        )
        if safety_result:
            classification = _merge_content_safety(classification, safety_result)
        result = {"classification": classification}
        if safety_error:
            result["error"] = f"content_safety_failed:{type(safety_error).__name__}"
        return result
    except Exception as exc:  # pragma: no cover
        logger.warning("Classification LLM failed; falling back to heuristics: %s", exc)
        classification = _heuristic_classification(state)
        if safety_result:
            classification = _merge_content_safety(classification, safety_result)
        return {
            "classification": classification,
            "error": f"classification_fallback:{type(exc).__name__}",
        }
