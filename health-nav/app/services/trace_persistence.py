import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import settings
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.metrics.registry import record_judgement, record_sampling
from app.services.answer_judge import judge, outcome_of
from app.services.sampling import decide
from app.services.versions import build_versions, refresh_dynamic

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


async def persist_agent_trace(
    request: ChatRequest,
    trace_id: str,
    started_at_utc: datetime,
    latency_ms: int,
    result: AgentState | None = None,
    error: BaseException | None = None,
) -> None:
    """Best-effort trace persistence through the internal .NET API."""
    completed_at_utc = utc_now()
    # Keeps the index and knowledge-base versions in the traces current; never raises.
    await refresh_dynamic()
    judgement = None
    if result is not None:
        record_sampling(decide(result).reasons)
        try:
            judgement = await judge(result)
            record_judgement(outcome_of(judgement))
        except Exception:  # the trace must be saved whatever the judge does
            logger.warning("answer_judge_unexpected_failure trace_id=%s", trace_id, exc_info=True)
    payload: dict[str, Any] = {
        "traceId": result.trace_id if result else trace_id,
        "conversationId": request.conversation_id,
        "communityId": request.community_id,
        "userIdentifier": request.user_id,
        "userMessage": request.message,
        "intent": result.intent if result else None,
        "agentName": result.agent_name if result else None,
        "finalResponse": result.response_text if result else None,
        "steps": result.steps if result else [],
        "toolUsage": result.tool_usage if result else [],
        "crisis": result.crisis if result else False,
        "blocked": result.blocked if result else False,
        "succeeded": error is None,
        "startedAtUtc": started_at_utc.isoformat(),
        "completedAtUtc": completed_at_utc.isoformat(),
        "latencyMs": latency_ms,
        "errorType": type(error).__name__ if error else None,
        "errorMessage": str(error) if error else None,
        "promptTokens": result.prompt_tokens if result else None,
        "completionTokens": result.completion_tokens if result else None,
        "totalTokens": result.total_tokens if result else None,
        "costUsd": result.cost_usd if result else None,
        "resolved": result.resolved if result else False,
        "resolutionReason": result.resolution_reason if result else None,
        "noResult": result.no_result if result else False,
        "traceMetadata": _build_trace_metadata(result, judgement),
    }

    url = f"{settings.peerliv_api_base}/api/internal/ai/traces"
    headers = {
        "x-service-token": settings.peerliv_internal_api_token,
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(
            timeout=2.0, verify=settings.internal_api_verify_ssl
        ) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
    except Exception as exc:
        logger.warning(
            "AI trace persistence failed trace_id=%s error_type=%s",
            trace_id,
            type(exc).__name__,
        )


def _build_trace_metadata(result: AgentState | None, judgement: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if result is None:
        return None

    # `versions` goes first: if stored metadata is ever cut down to fit a size limit, the
    # sections written last are the ones lost, and this is the part that must survive.
    metadata: dict[str, Any] = {
        "versions": build_versions(result),
        # Second, for the same reason: it is small and must survive any size cut.
        "sampling": decide(result).to_dict(),
    }
    if judgement:
        # Third, and small, for the same reason.
        metadata["judge"] = judgement
    if result.injection:
        metadata["injection"] = result.injection
    if result.condense:
        metadata["condense"] = result.condense
    if result.step_timings:
        metadata["stepTimings"] = result.step_timings
    if result.tool_timings:
        metadata["toolTimings"] = result.tool_timings
    if result.tool_timing_details:
        metadata["toolTimings"] = result.tool_timing_details
    if result.llm_calls:
        metadata["llmCalls"] = result.llm_calls
    if result.search_debug:
        metadata["searchDebug"] = result.search_debug
    if result.rag_diagnostics:
        metadata["ragDiagnostics"] = result.rag_diagnostics
    if result.safety_metadata:
        metadata["safety"] = result.safety_metadata
    metadata["agent"] = "health-nav"
    metadata["resolved"] = result.resolved
    metadata["resolutionReason"] = result.resolution_reason
    metadata["noResult"] = result.no_result
    metadata["memoryLoaded"] = result.memory_loaded
    metadata["memorySource"] = result.memory_source
    metadata["previousIntent"] = result.previous_intent
    metadata["previousTraceId"] = result.previous_trace_id
    metadata["followUpResolvedFromMemory"] = result.follow_up_resolved_from_memory
    metadata["searchContextRefreshed"] = result.search_context_refreshed
    metadata["contextCarriedForward"] = result.context_carried_forward
    metadata["costUsd"] = result.cost_usd
    metadata["resolutionDefinition"] = (
        "Grounded useful answer, not no-result/fallback-only, and not an immediate "
        "repeated same-intent query."
    )

    return metadata or None
