import logging
import os
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException

# ── Configure LangSmith BEFORE any LangChain imports ─────────────────────────
# LangChain reads LANGCHAIN_TRACING_V2 and LANGCHAIN_API_KEY at import time.
# These must be in os.environ before the first LangChain import or tracing
# silently does nothing.
from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment
from shared.observability import configure_azure_observability, install_fastapi_observability

configure_langsmith_environment(settings)
configure_azure_observability("peerliv-moderation")

# ── LangChain imports AFTER tracing is configured ────────────────────────────
from app.graph.workflow import moderation_graph
from app.schemas.request import ModerationRequest
from app.schemas.state import ModerationState, coerce_state
from app.services.langsmith_tracing import langsmith_run_context

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)


# ── Startup checks ────────────────────────────────────────────────────────────
async def check_langsmith_connectivity():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get("https://api.smith.langchain.com/ok")
            logger.info(
                "LangSmith connectivity: %s | project=%s | key_length=%d",
                r.status_code,
                settings.langsmith_project,
                len(settings.langsmith_api_key),
            )
    except Exception as e:
        logger.error("LangSmith connectivity FAILED: %s", e)


# ── Single lifespan ───────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_: FastAPI):
    await check_langsmith_connectivity()
    yield


# ── Single app instance ───────────────────────────────────────────────────────
app = FastAPI(title="PeerLiv Moderation Agent", lifespan=lifespan)
install_fastapi_observability(app, "peerliv-moderation")


# ── Auth ──────────────────────────────────────────────────────────────────────
def validate_service_token(token: str | None) -> None:
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/v1/health")
async def health() -> dict:
    return {"status": "ok", "service": "peerliv-moderation-agent"}


@app.post("/v1/moderation/review")
async def review(
    request: ModerationRequest,
    x_service_token: str | None = Header(default=None),
):
    validate_service_token(x_service_token)

    state = ModerationState(
        title=request.title,
        body=request.body,
        community_name=request.communityName,
        content_type=request.contentType,
        content_id=request.contentId,
        author_user_id=request.authorUserId,
        trace_id=request.traceId or uuid.uuid4().hex[:12],
    )

    with langsmith_run_context(settings):
        result = await moderation_graph.ainvoke(state)

    result_state = coerce_state(result)
    logger.info(
        "Moderation decision completed trace_id=%s decision=%s confidence=%.2f",
        result_state.trace_id,
        result_state.decision,
        result_state.confidence,
    )

    return {
        "decision":         result_state.decision,
        "confidence":       result_state.confidence,
        "reason":           result_state.reason,
        "authorMessage":    result_state.author_message,
        "escalationNote":   result_state.escalation_note,
        "dimensionsFlagged": result_state.dimensions_flagged,
        "routing":           result_state.routing,
        "resolved":          None,
        "traceId":          result_state.trace_id,
    }
