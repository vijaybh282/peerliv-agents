import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment

configure_langsmith_environment(settings)

from app.graph.workflow import run_engagement_workflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def _scheduler():
    while True:
        await asyncio.sleep(6 * 3600)
        try:
            result = await run_engagement_workflow()
            logger.info("Engagement run completed %s", result)
        except Exception as exc:
            logger.warning("Engagement run failed will retry error=%s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_scheduler())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="PeerLiv Engagement Agent", lifespan=lifespan)


class MemberProfileUpsertRequest(BaseModel):
    user_id: int
    handle: str


@app.get("/v1/health")
async def health():
    return {"status": "ok", "service": "peerliv-engagement-agent"}


@app.post("/v1/engagement/run")
async def trigger_run():
    return await run_engagement_workflow()


@app.post("/v1/member-profiles/upsert")
async def upsert_member_profile_endpoint(request: MemberProfileUpsertRequest):
    from shared.internal_api.member_profiles import upsert_member_profile

    await upsert_member_profile(request.user_id, request.handle)
    return {"status": "ok"}
