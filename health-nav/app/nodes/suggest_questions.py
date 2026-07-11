import asyncio
import logging
import time

from app.prompts.suggest_questions_prompt import build_suggest_questions_prompt, parse_suggested_questions
from app.prototypes.trusted_knowledge.service import trusted_search_with_diagnostics
from app.schemas.appointment_state import AppointmentState
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from app.tools.appointment_tools import get_appointment_context
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)


async def suggest_questions(state: AppointmentState) -> dict:
    started_at = time.perf_counter()
    context = await get_appointment_context(state.appointment_id)

    condition = context.get("condition")
    doctor_specialty = context.get("doctorSpecialty")
    prep_items = context.get("prepItems") or []
    prep_notes = [
        str(item.get("rawText") or "").strip()
        for item in prep_items
        if isinstance(item, dict) and item.get("rawText")
    ]

    # trusted_search_with_diagnostics is synchronous (Qdrant + embedding calls) —
    # must be off the event loop, per health-nav's documented prototype constraint.
    query = condition or " ".join(prep_notes[:5]) or "appointment preparation"
    trusted_response = await asyncio.to_thread(
        trusted_search_with_diagnostics,
        query=query,
    )
    trusted_context = [item.title for item in trusted_response.items]

    route = route_for("health-nav", "appointment_suggest_questions")
    llm = get_llm(temperature=0.3, deployment=route.deployment)
    prompt = build_suggest_questions_prompt(
        condition=condition,
        doctor_specialty=doctor_specialty,
        prep_notes=prep_notes,
        trusted_context=trusted_context,
    )

    with llm_call_context(
        "appointment_suggest_questions",
        provider=route.provider,
        model=route.model,
        deployment=route.deployment or route.model,
        routing_tier=route.tier,
    ):
        response = await llm.ainvoke(prompt)

    questions = parse_suggested_questions(response.content)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "Appointment suggest_questions completed trace_id=%s appointment_id=%s question_count=%s trusted_sources=%s latency_ms=%s",
        state.trace_id,
        state.appointment_id,
        len(questions),
        len(trusted_context),
        latency_ms,
    )

    return {
        "context": context,
        "steps": state.steps + ["suggest_questions"],
        "tool_usage": state.tool_usage
        + [
            "mcp:get_appointment_context",
            "qdrant:trusted_knowledge_search",
            f"{route.provider}:{route.model}:appointment_suggest_questions",
        ],
        "result": {
            "questions": questions,
            "trustedSourcesUsed": len(trusted_context),
        },
    }
