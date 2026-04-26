import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException

from app.config import settings
from app.graph.workflow import moderation_graph
from app.schemas.request import ModerationRequest
from app.schemas.state import ModerationState, coerce_state
from app.services.langsmith_tracing import (
    configure_langsmith_environment,
    langsmith_run_context,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_service_token(token: str | None) -> None:
    # This validates inbound .NET -> Python calls only.
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_langsmith_environment(settings)
    yield


app = FastAPI(title="PeerLiv Moderation Agent", lifespan=lifespan)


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
        "decision": result_state.decision,
        "confidence": result_state.confidence,
        "reason": result_state.reason,
        "authorMessage": result_state.author_message,
        "escalationNote": result_state.escalation_note,
        "dimensionsFlagged": result_state.dimensions_flagged,
        "traceId": result_state.trace_id,
    }
