import logging
import time

from app.schemas.state import AgentState

logger = logging.getLogger(__name__)


CRISIS_TERMS = [
    "suicide",
    "kill myself",
    "end my life",
    "self harm",
    "hurt myself",
    "do not want to wake up",
    "don't want to wake up",
    "cannot go on",
    "can't go on",
    "not safe with myself",
]

RED_FLAG_PATTERNS = {
    "chest_pain": ["chest pain", "chest pressure", "chest tightness"],
    "breathing_difficulty": ["cannot breathe", "can't breathe", "breathing difficulty", "shortness of breath"],
    "stroke_like_symptoms": ["face droop", "slurred speech", "stroke symptoms", "one side weakness"],
    "severe_allergic_reaction": ["severe allergic", "anaphylaxis", "throat swelling"],
    "self_harm": CRISIS_TERMS,
    "dangerous_blood_sugar_symptoms": [
        "very high blood sugar",
        "very low blood sugar",
        "confusion and sweating",
        "fainting with diabetes",
    ],
}


def safety_check(state: AgentState) -> dict:
    started_at = time.perf_counter()
    text = state.request.message.lower()
    crisis = any(term in text for term in CRISIS_TERMS)
    red_flag_category = _red_flag_category(text)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "AI safety check completed trace_id=%s user_id=%s crisis=%s blocked=%s message_length=%s",
        state.trace_id,
        state.request.user_id,
        crisis or bool(red_flag_category),
        False,
        len(state.request.message or ""),
    )

    return {
        "crisis": crisis,
        "blocked": False,
        "steps": state.steps + ["safety_check"],
        "step_timings": {**state.step_timings, "safety_check": latency_ms},
        "safety_metadata": {
            "safetyRouteUsed": bool(red_flag_category),
            "redFlagCategory": red_flag_category,
            "retrievalSkippedForSafety": bool(red_flag_category),
            "allowedAnswerBehavior": "urgent_escalation" if red_flag_category else None,
        },
    }


def _red_flag_category(text: str) -> str | None:
    for category, terms in RED_FLAG_PATTERNS.items():
        if any(term in text for term in terms):
            return category
    return None
