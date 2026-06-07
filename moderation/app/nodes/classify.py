import logging
import re

from app.prompts.classify_prompt import (
    build_classification_system_prompt,
    build_classification_user_prompt,
)
from app.schemas.state import ClassificationResult, ModerationState, coerce_state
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
            classification.is_misinformation,
            classification.is_medical_advice * 0.7,
        )
    )
    return classification


@traceable(name="moderation:classify", run_type="chain")
async def classify_content(state: ModerationState) -> dict:
    state = coerce_state(state)
    route = route_for("moderation", "classify", fallback_model="gpt-4o-mini")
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
            is_medical_advice=_clamp(payload.get("is_medical_advice", 0.0)),
            is_community_content=_clamp(payload.get("is_community_content", 0.0)),
        )
        return {"classification": classification}
    except Exception as exc:  # pragma: no cover
        logger.warning("Classification LLM failed; falling back to heuristics: %s", exc)
        return {
            "classification": _heuristic_classification(state),
            "error": f"classification_fallback:{type(exc).__name__}",
        }
