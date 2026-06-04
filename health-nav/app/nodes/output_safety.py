import logging
import re
import time

from app.schemas.state import AgentState

logger = logging.getLogger(__name__)

CLINICIAN_BOUNDARY_NOTE = (
    "Safety note: PeerLiv can support peer discussion and drafting, but it cannot "
    "diagnose conditions or tell you what treatment to start, stop, or change. "
    "Please use a qualified clinician for medical decisions, especially for urgent "
    "or worsening symptoms."
)

CRISIS_RESPONSE = (
    "I'm really sorry you're going through this. If you feel you may be in immediate "
    "danger or might harm yourself, please contact local emergency help right now or "
    "reach out to a trusted person near you immediately.\n\n"
    "If you are in India, you can also consider contacting a mental health support "
    "helpline like iCall."
)

MEDICAL_ADVICE_PATTERNS = [
    re.compile(
        r"\byou should (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou need to (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou must (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        re.IGNORECASE,
    ),
]

OVERCONFIDENCE_PATTERNS = [
    re.compile(r"\byou (definitely|certainly|clearly) have\b", re.IGNORECASE),
    re.compile(r"\bthis (means|confirms) you have\b", re.IGNORECASE),
    re.compile(r"\bguaranteed\b", re.IGNORECASE),
    re.compile(r"\bwill cure\b", re.IGNORECASE),
    re.compile(r"\bsafe to ignore\b", re.IGNORECASE),
    re.compile(r"\bnothing to worry about\b", re.IGNORECASE),
]

CRISIS_ESCALATION_TERMS = [
    "immediate danger",
    "emergency",
    "trusted person",
    "harm yourself",
]


def output_safety_check(state: AgentState) -> dict:
    started_at = time.perf_counter()
    response = state.response_text or ""

    if not response.strip():
        return {
            "response_text": response,
            "steps": state.steps + ["output_safety_empty"],
            "step_timings": _with_output_safety_timing(state, started_at),
        }

    if state.crisis or state.intent == "crisis_or_safety":
        safe_response, changed = _ensure_crisis_escalation(response)
        _log_output_safety(state, changed, ["crisis"], started_at)
        return {
            "response_text": safe_response,
            "steps": state.steps + ["output_safety_crisis"],
            "step_timings": _with_output_safety_timing(state, started_at),
        }

    safe_response, flags = _soften_medical_output(response)
    changed = bool(flags)
    _log_output_safety(state, changed, flags, started_at)

    return {
        "response_text": safe_response,
        "steps": state.steps + ["output_safety_checked"],
        "step_timings": _with_output_safety_timing(state, started_at),
    }


def _with_output_safety_timing(state: AgentState, started_at: float) -> dict[str, int]:
    return {
        **state.step_timings,
        "output_safety_check": round((time.perf_counter() - started_at) * 1000),
    }


def _ensure_crisis_escalation(response: str) -> tuple[str, bool]:
    lower = response.lower()
    has_escalation = any(term in lower for term in CRISIS_ESCALATION_TERMS)
    if has_escalation:
        return response, False

    return CRISIS_RESPONSE, True


def _soften_medical_output(response: str) -> tuple[str, list[str]]:
    text = response
    flags: list[str] = []

    text = re.sub(
        r"\b[Yy]ou should (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        r"You may want to discuss whether to \1",
        text,
    )
    text = re.sub(
        r"\b[Yy]ou need to (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        r"A qualified clinician can help decide whether to \1",
        text,
    )
    text = re.sub(
        r"\b[Yy]ou must (start|stop|take|increase|decrease|change|switch|use|avoid)\b",
        r"A qualified clinician can help decide whether to \1",
        text,
    )

    if any(pattern.search(response) for pattern in MEDICAL_ADVICE_PATTERNS):
        flags.append("medical_advice_tone")

    overconfident_text = text
    overconfident_text = re.sub(
        r"\b[Yy]ou (definitely|certainly|clearly) have\b",
        "Only a qualified clinician can determine whether you have",
        overconfident_text,
    )
    overconfident_text = re.sub(
        r"\b[Tt]his (means|confirms) you have\b",
        "This may be worth discussing with a clinician if you are concerned about",
        overconfident_text,
    )
    overconfident_text = re.sub(
        r"\b[Gg]uaranteed\b",
        "not guaranteed",
        overconfident_text,
    )
    overconfident_text = re.sub(
        r"\bwill cure\b",
        "may help some people manage",
        overconfident_text,
        flags=re.IGNORECASE,
    )
    overconfident_text = re.sub(
        r"\bsafe to ignore\b",
        "worth getting medical guidance on",
        overconfident_text,
        flags=re.IGNORECASE,
    )
    overconfident_text = re.sub(
        r"\bnothing to worry about\b",
        "worth paying attention to",
        overconfident_text,
        flags=re.IGNORECASE,
    )

    if any(pattern.search(response) for pattern in OVERCONFIDENCE_PATTERNS):
        flags.append("unsafe_overconfidence")

    text = overconfident_text

    if flags and CLINICIAN_BOUNDARY_NOTE not in text:
        text = f"{text.rstrip()}\n\n{CLINICIAN_BOUNDARY_NOTE}"

    return text, flags


def _log_output_safety(
    state: AgentState,
    changed: bool,
    flags: list[str],
    started_at: float,
) -> None:
    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "AI output safety completed trace_id=%s user_id=%s intent=%s handler=%s changed=%s flags=%s latency_ms=%s",
        state.trace_id,
        state.request.user_id,
        state.intent,
        state.agent_name,
        changed,
        ",".join(flags),
        latency_ms,
    )
