import logging
import time

from app.nodes.safety import CRISIS_TERMS, _red_flag_category
from app.schemas.appointment_state import AppointmentState

logger = logging.getLogger(__name__)


def safety_check_appointment(state: AppointmentState) -> dict:
    started_at = time.perf_counter()
    text = (state.raw_text or state.doctor_raw_notes or "").lower()
    crisis = any(term in text for term in CRISIS_TERMS)
    red_flag_category = _red_flag_category(text)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "Appointment safety check completed trace_id=%s appointment_id=%s step=%s crisis=%s red_flag=%s latency_ms=%s",
        state.trace_id,
        state.appointment_id,
        state.step,
        crisis or bool(red_flag_category),
        red_flag_category,
        latency_ms,
    )

    return {
        "crisis": crisis,
        "blocked": False,
        "steps": state.steps + ["safety_check_appointment"],
        "safety_metadata": {
            "safetyRouteUsed": bool(red_flag_category),
            "redFlagCategory": red_flag_category,
            "retrievalSkippedForSafety": bool(red_flag_category),
        },
    }
