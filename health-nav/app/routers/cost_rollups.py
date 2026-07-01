from __future__ import annotations

import asyncio
import logging
from datetime import date

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from shared.cost.rollup import (
    build_rollup_payloads,
    check_payload_budgets,
    post_rollup,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/ai-cost", tags=["internal-ai-cost"])


class CostRollupRunRequest(BaseModel):
    from_day: date = Field(alias="from")
    to_day: date = Field(alias="to")
    agent: str | None = None
    replace: bool = True


def _validate_service_token(token: str | None) -> None:
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


@router.post("/rollups/run")
async def run_cost_rollup(
    request: CostRollupRunRequest,
    x_service_token: str | None = Header(default=None),
) -> dict:
    _validate_service_token(x_service_token)

    payloads = await asyncio.to_thread(
        build_rollup_payloads,
        request.from_day,
        request.to_day,
        agent=request.agent,
    )
    if request.replace:
        for payload in payloads:
            payload["replace"] = True

    posted: list[dict] = []
    skipped: list[dict] = []
    budget_statuses: dict[str, dict[str, str]] = {}
    for payload in payloads:
        budget_statuses[str(payload["day"])] = check_payload_budgets(payload)
        if not payload.get("items"):
            skipped.append({"day": payload.get("day"), "reason": "no_items"})
            continue

        result = await post_rollup(payload)
        posted.append({"day": payload.get("day"), "result": result})

    logger.info(
        "AI cost rollup completed from=%s to=%s agent=%s posted=%s skipped=%s",
        request.from_day,
        request.to_day,
        request.agent,
        len(posted),
        len(skipped),
    )

    return {
        "from": request.from_day.isoformat(),
        "to": request.to_day.isoformat(),
        "agent": request.agent,
        "replace": request.replace,
        "posted": posted,
        "skipped": skipped,
        "budgetStatuses": budget_statuses,
    }
