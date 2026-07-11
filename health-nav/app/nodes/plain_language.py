import logging
import time

from app.prompts.plain_language_prompt import build_plain_language_prompt, parse_plain_language
from app.schemas.appointment_state import AppointmentState
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)


async def plain_language(state: AppointmentState) -> dict:
    """Highest-risk node: translates doctor notes into plain language only.

    Deliberately calls a single pinned deployment with no fallback-to-another-
    model/provider retry path — that absence of a retry branch is the entire
    "pinned, no silent fallback" guarantee for this node. A failed call surfaces
    as an error to the caller rather than silently trying a different model.
    """
    started_at = time.perf_counter()

    route = route_for("health-nav", "appointment_plain_language")
    llm = get_llm(temperature=0.0, deployment=route.deployment)
    prompt = build_plain_language_prompt(doctor_raw_notes=state.doctor_raw_notes or "")

    with llm_call_context(
        "appointment_plain_language",
        provider=route.provider,
        model=route.model,
        deployment=route.deployment or route.model,
        routing_tier=route.tier,
    ):
        response = await llm.ainvoke(prompt)

    parsed = parse_plain_language(response.content)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "Appointment plain_language completed trace_id=%s appointment_id=%s deferred=%s latency_ms=%s",
        state.trace_id,
        state.appointment_id,
        parsed["deferred"],
        latency_ms,
    )

    return {
        "steps": state.steps + ["plain_language"],
        "tool_usage": state.tool_usage + [f"{route.provider}:{route.model}:appointment_plain_language"],
        "result": {
            "plainLanguage": parsed["plain_language"],
            "deferred": parsed["deferred"],
        },
    }
