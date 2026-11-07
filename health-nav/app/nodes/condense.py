import logging
import time

from app.config import settings
from app.nodes.classify import _intent_from_request_mode
from app.schemas.state import AgentState
from app.services.condense import CONTINUABLE_INTENTS, CondenseResult, condense_message, is_continuation
from app.services.followups import resolve_follow_up
from app.services.red_flags import find_red_flag, is_crisis

logger = logging.getLogger(__name__)


async def condense_question(state: AgentState) -> dict:
    """Rewrite a vague follow-up as a standalone question so intent rules and search can use it.

    Does nothing (and records nothing) when the switch is off or the conversation has no history.
    Otherwise it records what it did under ``condense`` for the trace.
    """
    if not settings.condense_question_enabled or not state.request.history:
        return {}

    started_at = time.perf_counter()
    result = await _condense(state)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    logger.info(
        "AI condense completed trace_id=%s user_id=%s applied=%s reason=%s latency_ms=%s history_turns=%s",
        state.trace_id,
        state.request.user_id,
        result.applied,
        result.reason,
        latency_ms,
        len(state.request.history),
    )

    update: dict = {
        "condense": result.to_dict(),
        "step_timings": {**state.step_timings, "condense_question": latency_ms},
    }
    if not result.applied:
        return update

    update.update(
        {
            "condensed_message": result.text,
            "effective_message": result.text,
            "steps": state.steps + ["condense_question"],
            "tool_usage": state.tool_usage + ["azure_openai:condense_question"],
        }
    )
    update.update(_safety_of(result.text, state))

    # "What about for kids?" after a post search is another post search, not a new kind of question.
    # Without this the classifier reads the rewritten question on its own and can call it educational.
    continued = _continued_intent(state)
    if continued:
        update["condense"] = {**update["condense"], "continuesIntent": continued}
    return update


def _continued_intent(state: AgentState) -> str | None:
    if not is_continuation(state.request.message):
        return None
    previous = next((turn.intent for turn in reversed(state.request.history) if turn.intent), None)
    previous = previous or state.previous_intent
    return previous if previous in CONTINUABLE_INTENTS else None


async def _condense(state: AgentState) -> CondenseResult:
    # Never spend a call, or reshape the message, on a safety route.
    if state.crisis or state.safety_metadata.get("redFlagCategory"):
        return CondenseResult(reason="safety_route")
    # A message Prompt Shields flagged as an attack gets the generic reply, so it is not worth a model
    # call, and the attack text should not be handed to another model.
    if state.injection.get("attack"):
        return CondenseResult(reason="injection_flagged")
    # An explicit mode already decides the intent.
    if _intent_from_request_mode(state.request.mode):
        return CondenseResult(reason="mode_set")
    # Rules first: a follow-up the rules understand keeps its exact behaviour (for example
    # "show more" excludes the posts already shown).
    if resolve_follow_up(state):
        return CondenseResult(reason="rule_follow_up")

    return await condense_message(state.request.message, state.request.history)


def _safety_of(text: str, state: AgentState) -> dict:
    """The safety check, run again on the rewritten text.

    The earlier messages are untrusted, so the rewrite could bring in words the member's own
    message did not have. If it trips the crisis or red-flag check, set the same fields the first
    check sets so the classifier takes its existing safety route.
    """
    crisis = is_crisis(text)
    match = find_red_flag(text)
    if not crisis and not match:
        return {}

    category = match.category if match else None
    logger.warning(
        "AI condense escalated trace_id=%s user_id=%s crisis=%s red_flag=%s",
        state.trace_id,
        state.request.user_id,
        crisis,
        category,
    )
    update: dict = {
        "crisis": crisis or state.crisis,
        "steps": state.steps + ["condense_question", "condense_safety_escalated"],
    }
    if category:
        update["safety_metadata"] = {
            **state.safety_metadata,
            "safetyRouteUsed": True,
            "redFlagCategory": category,
            "retrievalSkippedForSafety": True,
            "allowedAnswerBehavior": "urgent_escalation",
        }
    return update
