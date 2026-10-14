import logging
import time

from app.prompts.appointment_classify_prompt import build_classify_prompt, parse_classification
from app.schemas.appointment_state import AppointmentState
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from app.tools.appointment_tools import get_appointment_context
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)


async def classify_prep_item(state: AppointmentState) -> dict:
    started_at = time.perf_counter()
    context = await get_appointment_context(state.appointment_id)

    route = route_for("health-nav", "appointment_classify_prep")
    llm = get_llm(temperature=0.1, deployment=route.deployment)
    prompt = build_classify_prompt(
        raw_text=state.raw_text or "",
        condition=context.get("condition"),
    )

    with llm_call_context(
        "appointment_classify_prep",
        provider=route.provider,
        model=route.model,
        deployment=route.deployment or route.model,
        routing_tier=route.tier,
    ):
        response = await llm.ainvoke(prompt)

    parsed = parse_classification(response.content)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "Appointment classify_prep_item completed trace_id=%s appointment_id=%s item_type=%s priority=%s latency_ms=%s",
        state.trace_id,
        state.appointment_id,
        parsed["item_type"],
        parsed["priority"],
        latency_ms,
    )

    return {
        "context": context,
        "steps": state.steps + ["classify_prep_item"],
        "tool_usage": state.tool_usage
        + ["mcp:get_appointment_context", f"{route.provider}:{route.model}:appointment_classify_prep"],
        "result": {
            "itemType": parsed["item_type"],
            "priority": parsed["priority"],
            "normalizedText": parsed["normalized_text"],
        },
    }
