import logging
import time

from app.nodes.output_safety import CRISIS_RESPONSE, _soften_medical_output
from app.schemas.appointment_state import AppointmentState

logger = logging.getLogger(__name__)


def output_safety_check_appointment(state: AppointmentState) -> dict:
    started_at = time.perf_counter()

    if state.crisis or state.safety_metadata.get("redFlagCategory"):
        result = _crisis_result(state)
        _log(state, started_at, changed=True, note="crisis_override")
        return {
            "steps": state.steps + ["output_safety_crisis"],
            "result": result,
        }

    if state.step == "plain_language":
        plain_language_text = state.result.get("plainLanguage") or ""
        safe_text, flags = _soften_medical_output(plain_language_text)
        _log(state, started_at, changed=bool(flags), note=",".join(flags))
        return {
            "steps": state.steps + ["output_safety_checked"],
            "result": {**state.result, "plainLanguage": safe_text},
        }

    if state.step == "suggest_questions":
        questions = state.result.get("questions") or []
        safe_questions = []
        changed = False
        for question in questions:
            text = question.get("question_text", "")
            safe_text, flags = _soften_medical_output(text)
            changed = changed or bool(flags)
            safe_questions.append({**question, "question_text": safe_text})
        _log(state, started_at, changed=changed, note="questions_softened" if changed else "")
        return {
            "steps": state.steps + ["output_safety_checked"],
            "result": {**state.result, "questions": safe_questions},
        }

    _log(state, started_at, changed=False, note="")
    return {
        "steps": state.steps + ["output_safety_checked"],
        "result": state.result,
    }


def _crisis_result(state: AppointmentState) -> dict:
    if state.step == "plain_language":
        return {
            **state.result,
            "plainLanguage": CRISIS_RESPONSE,
            "deferred": True,
            "crisisDetected": True,
        }
    if state.step == "classify_prep_item":
        return {
            **state.result,
            "itemType": "SYMPTOM",
            "priority": "MUST_ASK",
            "normalizedText": None,
            "crisisDetected": True,
        }
    return {**state.result, "crisisDetected": True}


def _log(state: AppointmentState, started_at: float, *, changed: bool, note: str) -> None:
    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "Appointment output safety completed trace_id=%s appointment_id=%s step=%s changed=%s note=%s latency_ms=%s",
        state.trace_id,
        state.appointment_id,
        state.step,
        changed,
        note,
        latency_ms,
    )
