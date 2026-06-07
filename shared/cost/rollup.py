from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import json
import logging
import os
from typing import Any, Iterable

import httpx

from .budgets import check_budget
from .calc import cost_for_usage
from .langsmith_usage import extract_run_usage
from .pricing import load_pricing
from .schemas import TokenUsage

logger = logging.getLogger(__name__)


PROJECT_TO_AGENT = {
    "peerliv-chat-agent-dev": "health-nav",
    "peerliv-moderation-agent-dev": "moderation",
    "peerliv-engagement-agent-dev": "engagement",
}


@dataclass
class RollupBucket:
    agent: str
    provider: str
    model: str
    deployment: str | None
    run_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    missing_usage_count: int = 0


def build_rollup_payload(
    day: date,
    *,
    client: Any | None = None,
    project_to_agent: dict[str, str] | None = None,
    agent: str | None = None,
) -> dict[str, Any]:
    pricing = load_pricing()
    buckets: dict[tuple[str, str, str, str | None], RollupBucket] = {}
    client = client or _langsmith_client()
    agent_filter = _normalize_agent(agent)

    for project, agent in (project_to_agent or PROJECT_TO_AGENT).items():
        if agent_filter and agent != agent_filter:
            continue

        try:
            runs = _list_runs(client, project, day)
        except Exception as exc:
            if _is_langsmith_auth_error(exc):
                raise RuntimeError(
                    "LangSmith authentication failed. Check LANGSMITH_API_KEY and "
                    "LANGSMITH_ENDPOINT, and verify the key can read the PeerLiv projects."
                ) from exc
            raise

        for run in runs:
            usage = extract_run_usage(run)
            if not usage.model:
                usage_model = "unknown"
            else:
                usage_model = usage.model

            key = (agent, usage.provider, usage_model, usage.deployment)
            bucket = buckets.setdefault(
                key,
                RollupBucket(
                    agent=agent,
                    provider=usage.provider,
                    model=usage_model,
                    deployment=usage.deployment,
                ),
            )
            bucket.run_count += 1
            if usage.missing_usage:
                bucket.missing_usage_count += 1
                continue

            bucket.input_tokens += usage.input_tokens
            bucket.output_tokens += usage.output_tokens
            bucket.total_tokens += usage.total_tokens
            cost = cost_for_usage(
                usage.provider,
                usage_model,
                usage.deployment,
                usage.input_tokens,
                usage.output_tokens,
                pricing,
            )
            bucket.cost_usd += cost.total_cost_usd

    items = [_bucket_to_payload(bucket) for bucket in buckets.values()]
    return {
        "day": day.isoformat(),
        "source": "langsmith",
        "pricingVersion": pricing.pricing_version,
        "items": items,
    }


def build_rollup_payloads(
    from_day: date,
    to_day: date,
    *,
    client: Any | None = None,
    project_to_agent: dict[str, str] | None = None,
    agent: str | None = None,
) -> list[dict[str, Any]]:
    start, end = (from_day, to_day) if from_day <= to_day else (to_day, from_day)
    client = client or _langsmith_client()
    payloads: list[dict[str, Any]] = []
    current = start
    while current <= end:
        payloads.append(
            build_rollup_payload(
                current,
                client=client,
                project_to_agent=project_to_agent,
                agent=agent,
            )
        )
        current += timedelta(days=1)
    return payloads


async def post_rollup(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("items"):
        logger.info("Skipping AI cost rollup post day=%s reason=no_items", payload.get("day"))
        return {"skipped": True, "reason": "no_items", "day": payload.get("day")}

    base_url = (
        os.getenv("PEERLIV_API_BASE_URL")
        or os.getenv("PEERLIV_API_BASE")
        or "https://localhost:7025"
    ).rstrip("/")
    token = os.getenv("PEERLIV_INTERNAL_API_KEY") or os.getenv("PEERLIV_INTERNAL_API_TOKEN") or ""
    url = f"{base_url}/api/internal/ai-cost/rollups"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["x-service-token"] = token

    verify_ssl = os.getenv("PEERLIV_API_VERIFY_SSL", "false").lower() == "true"
    async with httpx.AsyncClient(timeout=20.0, verify=verify_ssl) as client:
        response = await client.post(url, json=payload, headers=headers)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                "PeerLiv AI cost rollup ingest failed "
                f"status={response.status_code} day={payload.get('day')} body={response.text}"
            ) from exc
        return response.json() if response.content else {"ok": True}


def check_payload_budgets(payload: dict[str, Any]) -> dict[str, str]:
    spend_by_agent: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for item in payload.get("items") or []:
        spend_by_agent[str(item["agent"])] += Decimal(str(item.get("costUsd") or "0"))

    return {
        agent: check_budget(
            agent=agent,
            day=str(payload["day"]),
            spend_usd=float(spend),
        )
        for agent, spend in spend_by_agent.items()
    }


def _bucket_to_payload(bucket: RollupBucket) -> dict[str, Any]:
    return {
        "agent": bucket.agent,
        "provider": bucket.provider,
        "model": bucket.model,
        "deployment": bucket.deployment,
        "runCount": bucket.run_count,
        "inputTokens": bucket.input_tokens,
        "outputTokens": bucket.output_tokens,
        "totalTokens": bucket.total_tokens,
        "costUsd": float(bucket.cost_usd.quantize(Decimal("0.000001"))),
        "missingUsageCount": bucket.missing_usage_count,
    }


def _list_runs(client: Any, project: str, day: date) -> Iterable[Any]:
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    try:
        return client.list_runs(
            project_name=project,
            start_time=start,
            end_time=end,
        )
    except TypeError:
        return client.list_runs(project_name=project)


def _langsmith_client() -> Any:
    from langsmith import Client

    api_key = os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        raise RuntimeError("LANGSMITH_API_KEY is required to fetch LangSmith runs.")

    return Client(
        api_key=api_key,
        api_url=os.getenv("LANGSMITH_ENDPOINT") or None,
    )


def _is_langsmith_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "auth" in name or "unauthorized" in message or "invalid token" in message


def _parse_day(value: str | None) -> date:
    if value:
        return datetime.strptime(value, "%Y-%m-%d").date()
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def _normalize_agent(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower().replace("_", "-")
    return {
        "healthnav": "health-nav",
        "chat": "health-nav",
        "evaluation": "eval",
        "evaluations": "eval",
    }.get(normalized, normalized)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roll up PeerLiv AI costs from LangSmith.")
    parser.add_argument("--day", help="UTC day to roll up, YYYY-MM-DD. Defaults to yesterday.")
    parser.add_argument("--from", dest="from_day", help="Start UTC day, YYYY-MM-DD.")
    parser.add_argument("--to", dest="to_day", help="End UTC day, YYYY-MM-DD.")
    parser.add_argument("--agent", help="Optional agent filter: health-nav, moderation, engagement, eval.")
    parser.add_argument("--dry-run", action="store_true", help="Print payload without posting.")
    args = parser.parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    if args.from_day or args.to_day:
        from_day = _parse_day(args.from_day)
        to_day = _parse_day(args.to_day) if args.to_day else from_day
    else:
        from_day = to_day = _parse_day(args.day)

    payloads = build_rollup_payloads(from_day, to_day, agent=args.agent)
    for payload in payloads:
        budget_statuses = check_payload_budgets(payload)
        if budget_statuses:
            logger.info("AI cost budget statuses day=%s statuses=%s", payload["day"], budget_statuses)

    if args.dry_run:
        print(json.dumps(payloads, indent=2, sort_keys=True))
        return

    import asyncio

    for payload in payloads:
        if not payload.get("items"):
            logger.info("AI cost rollup has no items day=%s; skipping post", payload["day"])
            continue

        result = asyncio.run(post_rollup(payload))
        logger.info("AI cost rollup posted day=%s result=%s", payload["day"], result)


if __name__ == "__main__":
    main()
