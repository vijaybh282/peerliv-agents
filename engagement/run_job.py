import asyncio
import os
import sys
from typing import Any

import httpx

from app.config import settings
from app.services.langsmith_tracing import configure_langsmith_environment


def _headers() -> dict[str, str]:
    return {"x-service-token": settings.peerliv_internal_api_token}


def _counts(result: dict[str, Any]) -> dict[str, int]:
    notified = int(result.get("notifications_sent") or 0)
    failed = int(result.get("notifications_failed") or 0)
    skipped = int(result.get("notifications_skipped") or 0)

    return {
        "notifiedCount": notified,
        "matchedCount": notified + failed + skipped,
    }


async def _acquire_run(trigger_source: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0, verify=settings.internal_api_verify_ssl) as client:
        response = await client.post(
            f"{settings.peerliv_api_base}/api/internal/engagement/acquire-run",
            json={"triggerSource": trigger_source},
            headers=_headers(),
        )
        response.raise_for_status()
        return response.json()


async def _complete_run(
    run_id: str,
    status: str,
    counts: dict[str, int] | None = None,
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "runId": run_id,
        "status": status,
        "error": error,
    }
    if counts:
        payload.update(counts)

    async with httpx.AsyncClient(timeout=15.0, verify=settings.internal_api_verify_ssl) as client:
        response = await client.post(
            f"{settings.peerliv_api_base}/api/internal/engagement/complete-run",
            json=payload,
            headers=_headers(),
        )
        response.raise_for_status()


async def run_once(trigger_source: str = "scheduled") -> dict[str, Any]:
    configure_langsmith_environment(settings)

    # Import after LangSmith setup so LangChain/LangGraph instrumentation sees the env.
    from app.graph.workflow import run_engagement_workflow

    acquisition = await _acquire_run(trigger_source)
    if not acquisition.get("acquired"):
        return {
            "acquired": False,
            "skipped": True,
            "reason": "engagement_run_already_in_progress",
        }

    run_id = str(acquisition["runId"])
    try:
        result = await run_engagement_workflow()
        counts = _counts(result)
        await _complete_run(run_id, "COMPLETED", counts=counts)
        return {
            "acquired": True,
            "skipped": False,
            "runId": run_id,
            **result,
            **counts,
        }
    except Exception as exc:
        await _complete_run(run_id, "FAILED", error=str(exc))
        raise


def main() -> int:
    trigger_source = os.getenv("ENGAGEMENT_TRIGGER_SOURCE", "scheduled")
    try:
        result = asyncio.run(run_once(trigger_source=trigger_source))
    except Exception as exc:
        print(f"Engagement run failed: {exc}", file=sys.stderr)
        return 1

    if result.get("skipped"):
        print("Engagement run already in progress - skipping.")
    else:
        print(f"Engagement run completed: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
