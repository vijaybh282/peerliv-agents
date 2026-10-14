import json
import logging
import time
import uuid
import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, Response, StreamingResponse
from dotenv import load_dotenv

from app.schemas.chat import ChatRequest

# ── Configure LangSmith BEFORE any LangChain imports ─────────────────────────
# LangChain reads LANGCHAIN_TRACING_V2 and LANGCHAIN_API_KEY at import time.
# These must be in os.environ before the first LangChain import or tracing
# silently does nothing — even if the env vars are correctly set in Azure.
load_dotenv()

from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment
from shared.observability import configure_azure_observability, install_fastapi_observability
from shared.service_auth import check_service_token

configure_langsmith_environment(settings)   # MUST run before workflow import
configure_azure_observability("peerliv-health-nav")

# ── LangChain / workflow imports AFTER tracing is configured ──────────────────
from app.graph.workflow import run_workflow
from app.graph.appointment_workflow import run_appointment_workflow
from app.schemas.appointment_requests import (
    ClassifyPrepItemRequest,
    PlainLanguageRequest,
    SuggestQuestionsRequest,
)
from app.metrics.registry import (
    content_type as metrics_content_type,
    metrics_response_body,
    record_agent_error,
    record_agent_success,
)
from app.routers.evals import router as evals_router
from app.routers.cost_rollups import router as cost_rollups_router
from app.routers.semantic_posts import router as semantic_posts_router
from app.services.logging_context import (
    bind_log_context,
    configure_json_logging,
    reset_log_context,
)
from app.services.trace_persistence import persist_agent_trace, utc_now

configure_json_logging(logging.INFO)
logger = logging.getLogger(__name__)
STREAM_MEDIA_TYPE = "application/x-ndjson"


# ── Startup connectivity check ────────────────────────────────────────────────
async def check_langsmith_connectivity() -> None:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get("https://api.smith.langchain.com/ok")
            logger.info(
                "LangSmith connectivity: %s | project=%s | key_length=%d",
                r.status_code,
                settings.langsmith_project,
                len(settings.langsmith_api_key),
            )
    except Exception as exc:
        logger.error("LangSmith connectivity FAILED: %s", exc)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    await check_langsmith_connectivity()
    task = None
    if settings.incremental_post_indexer_enabled:
        task = asyncio.create_task(_incremental_indexer())
        logger.warning(
            "Fallback semantic post poller enabled; run only one worker replica"
        )
    else:
        logger.info("Fallback semantic post poller disabled; using event/manual sync")
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


async def _incremental_indexer() -> None:
    from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
    from app.prototypes.semantic_posts.service import index_posts

    while True:
        await asyncio.sleep(max(settings.incremental_post_indexer_interval_seconds, 60))
        try:
            posts = await fetch_indexable_posts(
                limit=max(settings.incremental_post_indexer_batch_size, 1),
                offset=0,
            )
            if not posts:
                continue
            result = await asyncio.to_thread(
                index_posts,
                posts,
                recreate_collection=False,
            )
            logger.info(
                "Incremental semantic index completed indexed=%s unchanged=%s collection=%s",
                result.get("indexed"),
                result.get("unchanged", 0),
                result.get("collection"),
            )
        except Exception as exc:
            logger.warning(
                "Incremental semantic indexer error; will retry error=%s", exc
            )


app = FastAPI(title="PeerLiv Agent Service", lifespan=lifespan)
install_fastapi_observability(app, "peerliv-health-nav")
app.include_router(semantic_posts_router)
app.include_router(evals_router)
app.include_router(cost_rollups_router)

try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics"],
    ).instrument(app)
except Exception as exc:  # pragma: no cover - dependency may be absent in local test env.
    logger.warning("Prometheus FastAPI instrumentator unavailable: %s", type(exc).__name__)


# ── Auth ──────────────────────────────────────────────────────────────────────
def validate_service_token(token: str | None) -> None:
    check_service_token(token, expected=settings.service_token, app_env=settings.app_env)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _trace_id(value: str | None) -> str:
    return value.strip() if value and value.strip() else uuid.uuid4().hex[:12]


def _stream_event(event_type: str, **payload: object) -> str:
    return json.dumps({"type": event_type, **payload}, separators=(",", ":")) + "\n"


def _response_chunks(value: str, chunk_size: int = 96):
    text = value or ""
    for index in range(0, len(text), chunk_size):
        yield text[index : index + chunk_size]


def _memory_metadata(result) -> dict:
    return {
        "memoryLoaded": result.memory_loaded,
        "memorySource": result.memory_source,
        "previousIntent": result.previous_intent,
        "previousTraceId": result.previous_trace_id,
        "followUpResolvedFromMemory": result.follow_up_resolved_from_memory,
        "searchContextRefreshed": result.search_context_refreshed,
        "contextCarriedForward": result.context_carried_forward,
    }


def _trace_metadata(result) -> dict:
    metadata = _memory_metadata(result)
    if result.search_debug:
        metadata["searchDebug"] = result.search_debug
    if result.rag_diagnostics:
        metadata["ragDiagnostics"] = result.rag_diagnostics
    if result.safety_metadata:
        metadata["safety"] = result.safety_metadata
    return metadata


def _response_recent_context(result, started_at_utc) -> dict:
    structured_context = _structured_context_for_response(result)
    context = {
        "contextVersion": 1,
        "traceId": result.trace_id,
        "conversationId": result.request.conversation_id,
        "userMessage": result.request.message,
        "assistantResponse": result.response_text,
        "intent": result.intent,
        "previousIntent": result.intent,
        "agentName": result.agent_name,
        "steps": result.steps,
        "toolUsage": result.tool_usage,
        "startedAtUtc": started_at_utc.isoformat(),
        "origin": result.memory_source if result.memory_source in {"client", "snapshot"} else None,
        "structuredContext": structured_context,
    }
    result.context_carried_forward = bool(context.get("conversationId"))
    return context


def _structured_context_for_response(result) -> dict | None:
    if result.intent == "search_posts" and result.search_debug:
        search_results = result.search_debug.get("results") or []
        shown_post_ids = _shown_post_ids(result, search_results)
        if result.follow_up_action == "search_more":
            search_results = _merge_search_results(
                search_results,
                _inherited_search_results(result),
            )

        return {
            "search": {
                "lastQuery": result.search_debug.get("query"),
                "communityId": result.search_debug.get("communityId"),
                "communityName": result.search_debug.get("communityName"),
                "resultCount": (
                    len(search_results)
                    if result.follow_up_action == "search_more"
                    else result.search_debug.get("resultCount", 0)
                ),
                "results": search_results[:10],
                "shownPostIds": shown_post_ids,
            }
        }

    inherited_search = _inherited_search_context(result)
    if inherited_search:
        return {"search": inherited_search}

    return None


MAX_SHOWN_POST_IDS = 100


def _shown_post_ids(result, current_results: list[dict]) -> list[str]:
    """Every post shown for this search so far, oldest first, capped at the most recent 100.

    A "show more" turn adds to the ids carried from earlier turns; a fresh search starts over.
    """
    ids: list[str] = []
    if result.follow_up_action == "search_more":
        context = result.request.recent_context
        search = context.structured_context.search if context and context.structured_context else None
        if search:
            ids.extend(search.shown_post_ids)
            ids.extend(item.post_id or "" for item in search.results)
    ids.extend(str(item.get("postId") or "") for item in current_results)

    unique = list(dict.fromkeys(post_id.strip() for post_id in ids if post_id and post_id.strip()))
    return unique[-MAX_SHOWN_POST_IDS:]


def _inherited_search_results(result) -> list[dict]:
    context = result.request.recent_context
    if not context or not context.structured_context or not context.structured_context.search:
        return []

    return [
        {
            "postId": item.post_id,
            "title": item.title,
            "excerpt": item.excerpt,
            "communityName": item.community_name,
        }
        for item in context.structured_context.search.results
    ]


def _merge_search_results(previous: list[dict], current: list[dict]) -> list[dict]:
    merged: list[dict] = []
    seen: set[str] = set()

    for item in [*previous, *current]:
        post_id = str(item.get("postId") or "").strip()
        fallback_key = "|".join(
            str(item.get(key) or "").strip().lower()
            for key in ("title", "excerpt", "communityName")
        )
        key = post_id or fallback_key
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)

    return merged


def _inherited_search_context(result) -> dict | None:
    context = result.request.recent_context
    if not context or not context.structured_context or not context.structured_context.search:
        return None

    search = context.structured_context.search
    return {
        "lastQuery": search.last_query,
        "communityId": search.community_id,
        "communityName": search.community_name,
        "resultCount": search.result_count,
        "results": [
            {
                "postId": item.post_id,
                "title": item.title,
                "excerpt": item.excerpt,
                "communityName": item.community_name,
            }
            for item in search.results[:10]
        ],
        "shownPostIds": list(search.shown_post_ids),
    }


def _langsmith_request_context(
    trace_kind: str | None,
    *,
    suite: str | None = None,
    case_id: str | None = None,
    category: str | None = None,
    risk_area: str | None = None,
    run_id: str | None = None,
) -> dict:
    if (trace_kind or "").strip().lower() != "eval":
        return {}

    tags = ["eval"]
    for label, value in (
        ("suite", suite),
        ("category", category),
        ("risk", risk_area),
    ):
        if value:
            tags.append(f"{label}:{value}")

    return {
        "langsmith_trace_kind": "eval",
        "langsmith_tags": tags,
        "langsmith_metadata": {
            "eval_suite": suite,
            "eval_case_id": case_id,
            "eval_category": category,
            "eval_risk_area": risk_area,
            "eval_run_id": run_id,
            "eval_invocation": "endpoint",
        },
    }


def _persist_agent_trace_background(**kwargs) -> None:
    async def persist_safely() -> None:
        try:
            await persist_agent_trace(**kwargs)
        except Exception as exc:
            logger.warning(
                "AI trace background persistence failed trace_id=%s error_type=%s",
                kwargs.get("trace_id"),
                type(exc).__name__,
            )

    asyncio.create_task(persist_safely())


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/v1/health")
async def health() -> dict:
    return {"status": "ok", "service": "peerliv-agent"}


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=metrics_response_body(), media_type=metrics_content_type())


@app.post("/v1/agent/chat")
async def chat(
    request: ChatRequest,
    x_service_token: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
    x_langsmith_trace_kind: str | None = Header(default=None),
    x_langsmith_eval_suite: str | None = Header(default=None),
    x_langsmith_eval_case_id: str | None = Header(default=None),
    x_langsmith_eval_category: str | None = Header(default=None),
    x_langsmith_eval_risk_area: str | None = Header(default=None),
    x_langsmith_eval_run_id: str | None = Header(default=None),
):
    trace_id = _trace_id(x_trace_id)
    validate_service_token(x_service_token)
    log_context = bind_log_context(
        trace_id=trace_id,
        user_id=request.user_id,
        intent=None,
        handler=None,
    )

    started_at_utc = utc_now()
    started_at = time.perf_counter()
    try:
        logger.info(
            "AI workflow started trace_id=%s user_id=%s community_id=%s "
            "conversation_id=%s message_length=%s",
            trace_id,
            request.user_id,
            request.community_id,
            request.conversation_id,
            len(request.message or ""),
        )

        try:
            result = await run_workflow(
                request,
                trace_id=trace_id,
                **_langsmith_request_context(
                    x_langsmith_trace_kind,
                    suite=x_langsmith_eval_suite,
                    case_id=x_langsmith_eval_case_id,
                    category=x_langsmith_eval_category,
                    risk_area=x_langsmith_eval_risk_area,
                    run_id=x_langsmith_eval_run_id,
                ),
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            record_agent_error(latency_ms)
            logger.exception(
                "AI workflow failed trace_id=%s user_id=%s community_id=%s latency_ms=%s",
                trace_id,
                request.user_id,
                request.community_id,
                latency_ms,
            )
            await persist_agent_trace(
                request=request,
                trace_id=trace_id,
                started_at_utc=started_at_utc,
                latency_ms=latency_ms,
                error=exc,
            )
            raise

        bind_log_context(intent=result.intent, handler=result.agent_name)
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        record_agent_success(result, latency_ms)
        result.step_timings = {**result.step_timings, "trace_persistence": 0}
        _persist_agent_trace_background(
            request=request,
            trace_id=result.trace_id,
            started_at_utc=started_at_utc,
            latency_ms=latency_ms,
            result=result,
        )
        logger.info(
            "AI workflow completed trace_id=%s user_id=%s intent=%s handler=%s "
            "crisis=%s blocked=%s steps=%s tools=%s latency_ms=%s "
            "prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            result.trace_id,
            request.user_id,
            result.intent,
            result.agent_name,
            result.crisis,
            result.blocked,
            len(result.steps),
            len(result.tool_usage),
            latency_ms,
            result.prompt_tokens,
            result.completion_tokens,
            result.total_tokens,
        )

        response_recent_context = _response_recent_context(result, started_at_utc)
        return JSONResponse(
            content={
                "trace_id":          result.trace_id,
                "traceId":           result.trace_id,
                "intent":            result.intent,
                "use_case":          result.use_case,
                "useCase":           result.use_case,
                "agent_name":        result.agent_name,
                "agentName":         result.agent_name,
                "response":          result.response_text,
                "steps":             result.steps,
                "crisis":            result.crisis,
                "blocked":           result.blocked,
                "toolUsage":         result.tool_usage,
                "tool_usage":        result.tool_usage,
                "followUp":          result.follow_up,
                "followUpAction":    result.follow_up_action,
                "promptTokens":      result.prompt_tokens,
                "completionTokens":  result.completion_tokens,
                "totalTokens":       result.total_tokens,
                "totalCostUsd":      result.cost_usd,
                "resolved":          result.resolved,
                "resolutionReason":  result.resolution_reason,
                "noResult":          result.no_result,
                **_memory_metadata(result),
                "traceMetadata":     _trace_metadata(result),
                "responseRecentContext": response_recent_context,
                "prompt_tokens":     result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens":      result.total_tokens,
            },
            headers={"x-trace-id": result.trace_id},
        )
    finally:
        reset_log_context(log_context)


@app.post("/v1/agent/chat/stream")
async def chat_stream(
    request: ChatRequest,
    x_service_token: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
    x_langsmith_trace_kind: str | None = Header(default=None),
    x_langsmith_eval_suite: str | None = Header(default=None),
    x_langsmith_eval_case_id: str | None = Header(default=None),
    x_langsmith_eval_category: str | None = Header(default=None),
    x_langsmith_eval_risk_area: str | None = Header(default=None),
    x_langsmith_eval_run_id: str | None = Header(default=None),
):
    trace_id = _trace_id(x_trace_id)
    validate_service_token(x_service_token)

    async def event_stream():
        log_context = bind_log_context(
            trace_id=trace_id,
            user_id=request.user_id,
            intent=None,
            handler=None,
        )
        started_at_utc = utc_now()
        started_at = time.perf_counter()
        try:
            logger.info(
                "AI streaming workflow started trace_id=%s user_id=%s "
                "community_id=%s conversation_id=%s message_length=%s",
                trace_id,
                request.user_id,
                request.community_id,
                request.conversation_id,
                len(request.message or ""),
            )

            yield _stream_event("metadata", traceId=trace_id)
            yield _stream_event("status", message="Thinking")

            try:
                result = await run_workflow(
                    request,
                    trace_id=trace_id,
                    **_langsmith_request_context(
                        x_langsmith_trace_kind,
                        suite=x_langsmith_eval_suite,
                        case_id=x_langsmith_eval_case_id,
                        category=x_langsmith_eval_category,
                        risk_area=x_langsmith_eval_risk_area,
                        run_id=x_langsmith_eval_run_id,
                    ),
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started_at) * 1000)
                record_agent_error(latency_ms)
                logger.exception(
                    "AI streaming workflow failed trace_id=%s user_id=%s "
                    "community_id=%s latency_ms=%s",
                    trace_id,
                    request.user_id,
                    request.community_id,
                    latency_ms,
                )
                await persist_agent_trace(
                    request=request,
                    trace_id=trace_id,
                    started_at_utc=started_at_utc,
                    latency_ms=latency_ms,
                    error=exc,
                )
                yield _stream_event(
                    "error",
                    traceId=trace_id,
                    message="The assistant is unavailable right now. Please try again.",
                )
                yield _stream_event("done", traceId=trace_id)
                return

            bind_log_context(intent=result.intent, handler=result.agent_name)
            response_recent_context = _response_recent_context(result, started_at_utc)
            yield _stream_event(
                "metadata",
                traceId=result.trace_id,
                intent=result.intent,
                useCase=result.use_case,
                agentName=result.agent_name,
                steps=result.steps,
                crisis=result.crisis,
                blocked=result.blocked,
                toolUsage=result.tool_usage,
                followUp=result.follow_up,
                followUpAction=result.follow_up_action,
                promptTokens=result.prompt_tokens,
                completionTokens=result.completion_tokens,
                totalTokens=result.total_tokens,
                totalCostUsd=result.cost_usd,
                resolved=result.resolved,
                resolutionReason=result.resolution_reason,
                noResult=result.no_result,
                traceMetadata=_trace_metadata(result),
                responseRecentContext=response_recent_context,
                **_memory_metadata(result),
            )

            for chunk in _response_chunks(result.response_text):
                yield _stream_event("response_delta", delta=chunk)

            latency_ms = round((time.perf_counter() - started_at) * 1000)
            record_agent_success(result, latency_ms)
            result.step_timings = {**result.step_timings, "trace_persistence": 0}
            _persist_agent_trace_background(
                request=request,
                trace_id=result.trace_id,
                started_at_utc=started_at_utc,
                latency_ms=latency_ms,
                result=result,
            )
            logger.info(
                "AI streaming workflow completed trace_id=%s user_id=%s "
                "intent=%s handler=%s crisis=%s blocked=%s steps=%s tools=%s "
                "latency_ms=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                result.trace_id,
                request.user_id,
                result.intent,
                result.agent_name,
                result.crisis,
                result.blocked,
                len(result.steps),
                len(result.tool_usage),
                latency_ms,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
            )
            yield _stream_event("done", traceId=result.trace_id)
        finally:
            reset_log_context(log_context)

    return StreamingResponse(
        event_stream(),
        media_type=STREAM_MEDIA_TYPE,
        headers={"x-trace-id": trace_id, "Cache-Control": "no-cache"},
    )


# ── Appointment Companion routes ───────────────────────────────────────────────
# Separate from /v1/agent/chat: these are request/response AI steps for a
# specific appointment phase, not chat turns, so they get their own small
# graph (app/graph/appointment_workflow.py) rather than reusing AgentState.

@app.post("/v1/appointments/prep-items/classify")
async def classify_prep_item_route(
    request: ClassifyPrepItemRequest,
    x_service_token: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
):
    validate_service_token(x_service_token)
    trace_id = _trace_id(x_trace_id or request.trace_id)

    result = await run_appointment_workflow(
        appointment_id=request.appointment_id,
        step="classify_prep_item",
        trace_id=trace_id,
        raw_text=request.raw_text,
        prep_item_id=request.prep_item_id,
    )

    return JSONResponse(
        content={
            "itemType": result.result.get("itemType", "QUESTION"),
            "priority": result.result.get("priority"),
            "normalizedText": result.result.get("normalizedText"),
            "blocked": result.blocked,
            "crisis": result.crisis,
            "steps": result.steps,
            "toolUsage": result.tool_usage,
        },
        headers={"x-trace-id": result.trace_id},
    )


@app.post("/v1/appointments/questions/suggest")
async def suggest_questions_route(
    request: SuggestQuestionsRequest,
    x_service_token: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
):
    validate_service_token(x_service_token)
    trace_id = _trace_id(x_trace_id or request.trace_id)

    result = await run_appointment_workflow(
        appointment_id=request.appointment_id,
        step="suggest_questions",
        trace_id=trace_id,
    )

    questions = [
        {"questionText": q.get("question_text", ""), "priority": q.get("priority", "GOOD_TO_ASK")}
        for q in (result.result.get("questions") or [])
    ]

    return JSONResponse(
        content={
            "questions": questions,
            "blocked": result.blocked,
            "crisis": result.crisis,
            "steps": result.steps,
            "toolUsage": result.tool_usage,
        },
        headers={"x-trace-id": result.trace_id},
    )


@app.post("/v1/appointments/visit/plain-language")
async def plain_language_route(
    request: PlainLanguageRequest,
    x_service_token: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
):
    validate_service_token(x_service_token)
    trace_id = _trace_id(x_trace_id or request.trace_id)

    result = await run_appointment_workflow(
        appointment_id=request.appointment_id,
        step="plain_language",
        trace_id=trace_id,
        doctor_raw_notes=request.doctor_raw_notes,
    )

    return JSONResponse(
        content={
            "plainLanguage": result.result.get("plainLanguage", ""),
            "deferred": bool(result.result.get("deferred", False)),
            "crisisDetected": bool(result.result.get("crisisDetected", result.crisis)),
            "blocked": result.blocked,
            "steps": result.steps,
            "toolUsage": result.tool_usage,
        },
        headers={"x-trace-id": result.trace_id},
    )
