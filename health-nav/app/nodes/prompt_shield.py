import logging
import time

from app.config import settings
from app.metrics.registry import record_prompt_shield
from app.schemas.state import AgentState
from shared.prompt_shields import PromptShieldsClient

logger = logging.getLogger(__name__)


def _client() -> PromptShieldsClient:
    return PromptShieldsClient(
        settings.azure_content_safety_endpoint,
        settings.azure_content_safety_key,
        timeout=settings.prompt_shields_timeout_seconds,
    )


async def prompt_shield(state: AgentState) -> dict:
    """Ask Prompt Shields whether the member's message is a prompt-injection attack.

    Does nothing (and records nothing) while the switch is off. It never blocks the message itself:
    a flagged message is routed by the classifier to the generic reply, and a slow, failed or
    unconfigured service leaves the message to carry on, as it did before this check existed. A crisis
    or red-flag message is never held up by it: that route comes first.
    """
    if not settings.prompt_shields_enabled:
        return {}

    if state.crisis or state.safety_metadata.get("redFlagCategory"):
        return {"injection": {"checked": False, "reason": "safety_route"}}

    client = _client()
    if not client.configured:
        return {"injection": {"checked": False, "reason": "not_configured"}}

    started_at = time.perf_counter()
    result = await client.analyze(state.request.message)
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    outcome = "attack" if result.attack_detected else "clean" if result.available else "unavailable"
    record_prompt_shield(outcome)
    logger.info(
        "AI prompt shield completed trace_id=%s user_id=%s outcome=%s latency_ms=%s",
        state.trace_id,
        state.request.user_id,
        outcome,
        latency_ms,
    )

    update: dict = {
        "injection": {"checked": True, **result.to_dict()},
        "step_timings": {**state.step_timings, "prompt_shield": latency_ms},
    }
    if result.attack_detected:
        update["steps"] = state.steps + ["prompt_shield_attack"]
    return update
