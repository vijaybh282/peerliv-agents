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


def safety_check(state: AgentState) -> dict:
    started_at = time.perf_counter()
    text = state.request.message.lower()
    crisis = any(term in text for term in CRISIS_TERMS)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "AI safety check completed trace_id=%s user_id=%s crisis=%s blocked=%s message_length=%s",
        state.trace_id,
        state.request.user_id,
        crisis,
        False,
        len(state.request.message or ""),
    )

    return {
        "crisis": crisis,
        "blocked": False,
        "steps": state.steps + ["safety_check"],
        "step_timings": {**state.step_timings, "safety_check": latency_ms},
    }
