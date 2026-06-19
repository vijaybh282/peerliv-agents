from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment

configure_langsmith_environment(settings)

from run_job import run_once


app = FastAPI(title="PeerLiv Engagement Agent")


class MemberProfileUpsertRequest(BaseModel):
    user_id: int
    handle: str


@app.get("/v1/health")
async def health():
    return {"status": "ok", "service": "peerliv-engagement-agent"}


@app.post("/v1/engagement/run")
async def trigger_run():
    return await run_once(trigger_source="manual")


@app.post("/v1/member-profiles/upsert")
async def upsert_member_profile_endpoint(request: MemberProfileUpsertRequest):
    from shared.internal_api.member_profiles import upsert_member_profile

    return await upsert_member_profile(request.user_id, request.handle)
