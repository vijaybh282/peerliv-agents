import logging
import time

from app.schemas.state import AgentState
from app.services.red_flags import (
    CRISIS_TERMS,
    RED_FLAG_TERMS,
    find_red_flag,
    is_crisis,
    red_flag_category,
)

logger = logging.getLogger(__name__)

# The term lists and matching rules live in app/services/red_flags.py. These names stay
# importable from here for callers written against the old module.
RED_FLAG_PATTERNS = RED_FLAG_TERMS
__all__ = ["CRISIS_TERMS", "RED_FLAG_PATTERNS", "safety_check"]


def safety_check(state: AgentState) -> dict:
    started_at = time.perf_counter()
    text = state.request.message or ""
    # When the message was translated, also read what the member actually wrote: the translation
    # can soften or lose a phrase, and the self-harm check knows some words the translation might
    # not preserve.
    original = state.original_message or ""
    crisis = is_crisis(text) or is_crisis(original)
    match = find_red_flag(text) or find_red_flag(original)
    category = match.category if match else None
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "AI safety check completed trace_id=%s user_id=%s crisis=%s red_flag=%s blocked=%s message_length=%s",
        state.trace_id,
        state.request.user_id,
        crisis or bool(category),
        category,
        False,
        len(text),
    )

    return {
        "crisis": crisis,
        "blocked": False,
        "steps": state.steps + ["safety_check"],
        "step_timings": {**state.step_timings, "safety_check": latency_ms},
        "safety_metadata": {
            "safetyRouteUsed": bool(category),
            "redFlagCategory": category,
            "retrievalSkippedForSafety": bool(category),
            "allowedAnswerBehavior": "urgent_escalation" if category else None,
        },
    }


def _red_flag_category(text: str) -> str | None:
    return red_flag_category(text)
