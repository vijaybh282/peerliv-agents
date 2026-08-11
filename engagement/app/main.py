from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment
from shared.observability import configure_azure_observability, install_fastapi_observability

configure_langsmith_environment(settings)
configure_azure_observability("peerliv-engagement")

from run_job import run_once


app = FastAPI(title="PeerLiv Engagement Agent")
install_fastapi_observability(app, "peerliv-engagement")


class MemberProfileUpsertRequest(BaseModel):
    user_id: int
    handle: str


def validate_service_token(token: str | None) -> None:
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


@app.get("/v1/health")
async def health():
    return {"status": "ok", "service": "peerliv-engagement-agent"}


@app.post("/v1/engagement/run")
async def trigger_run(x_service_token: str | None = Header(default=None)):
    validate_service_token(x_service_token)
    return await run_once(trigger_source="manual")


@app.post("/v1/member-profiles/upsert")
async def upsert_member_profile_endpoint(
    request: MemberProfileUpsertRequest,
    x_service_token: str | None = Header(default=None),
):
    validate_service_token(x_service_token)
    from shared.internal_api.member_profiles import upsert_member_profile

    return await upsert_member_profile(request.user_id, request.handle)
