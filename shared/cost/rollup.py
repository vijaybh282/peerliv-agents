from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import json
import logging
import os
from typing import Any, Iterable

import httpx

from .budgets import check_budget
from .calc import cost_for_usage
from .langsmith_usage import ExtractedRunUsage, extract_run_usages
from .pricing import load_pricing, normalize_model, normalize_provider
from .resolution import RESOLUTION_DEFINITIONS, cost_per_resolved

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
    purpose: str
    raw_providers: set[str]
    raw_models: set[str]
    run_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    missing_usage_count: int = 0
    missing_model_count: int = 0
    missing_pricing_count: int = 0
    unpriced_input_tokens: int = 0
    unpriced_output_tokens: int = 0
    unpriced_total_tokens: int = 0
    unpriced_run_count: int = 0


@dataclass
class ResolutionBucket:
    agent: str
    resolved_count: int = 0
    unresolved_count: int = 0


def build_rollup_payload(
    day: date,
    *,
    client: Any | None = None,
    project_to_agent: dict[str, str] | None = None,
    agent: str | None = None,
) -> dict[str, Any]:
    pricing = load_pricing()
    buckets: dict[tuple[str, str, str, str | None, str], RollupBucket] = {}
    resolved_counts: dict[str, ResolutionBucket] = {}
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

        runs = list(runs)
        resolution_bucket = ResolutionBucket(agent=agent)
        usage_candidates: list[tuple[Any, ExtractedRunUsage]] = []
        for run in runs:
            _add_resolution_signal(resolution_bucket, run)
            for usage in extract_run_usages(run):
                usage_candidates.append((run, usage))

        for run, usage in _coalesce_usage_candidates(usage_candidates):
            if _should_skip_usage_run(run, usage):
                continue

            normalized = normalize_model(
                usage.model,
                deployment=usage.deployment,
                deployment_map=pricing.model_deployment_map or {},
            )
            usage_model = normalized.normalized_model
            usage_provider = normalized.provider or normalize_provider(usage.provider)
            usage_deployment = normalized.deployment

            key = (agent, usage_provider, usage_model, usage_deployment, usage.purpose)
            bucket = buckets.setdefault(
                key,
                RollupBucket(
                    agent=agent,
                    provider=usage_provider,
                    model=usage_model,
                    deployment=usage_deployment,
                    purpose=usage.purpose,
                    raw_providers=set(),
                    raw_models=set(),
                ),
            )
            bucket.raw_providers.add(usage.provider or "unknown")
            bucket.raw_models.add(usage.model or "unknown")
            bucket.run_count += 1
            if usage.missing_usage:
                bucket.missing_usage_count += 1
                continue

            bucket.input_tokens += usage.input_tokens
            bucket.output_tokens += usage.output_tokens
            bucket.total_tokens += usage.total_tokens
            cost = cost_for_usage(
                usage.provider,
                usage.model,
                usage_deployment,
                usage.input_tokens,
                usage.output_tokens,
                pricing,
            )
            bucket.cost_usd += cost.total_cost_usd
            if cost.pricing_missing:
                bucket.unpriced_run_count += 1
                bucket.unpriced_input_tokens += usage.input_tokens
                bucket.unpriced_output_tokens += usage.output_tokens
                bucket.unpriced_total_tokens += usage.total_tokens
                if usage_model == "unknown":
                    bucket.missing_model_count += 1
                else:
                    bucket.missing_pricing_count += 1

        if resolution_bucket.resolved_count or resolution_bucket.unresolved_count:
            resolved_counts[agent] = resolution_bucket

    items = [_bucket_to_payload(bucket) for bucket in buckets.values()]
    diagnostics = _pricing_diagnostics(items)
    resolution_items = _resolution_payloads(resolved_counts, items)
    return {
        "day": day.isoformat(),
        "source": "langsmith",
        "pricingVersion": pricing.pricing_version,
        **diagnostics,
        "resolutionItems": resolution_items,
        "items": items,
    }


def _should_skip_usage_run(run: Any, usage: ExtractedRunUsage) -> bool:
    if usage.source != "persisted_llm_call" and not _is_langsmith_llm_run(run):
        return True
    if _is_resolution_only_root_run(run, usage):
        return True
    if usage.missing_usage and _is_missing_model(usage.model) and not usage.deployment:
        return True
    return False


def _coalesce_usage_candidates(
    candidates: list[tuple[Any, ExtractedRunUsage]],
) -> list[tuple[Any, ExtractedRunUsage]]:
    langsmith_known = [
        (index, run, usage)
        for index, (run, usage) in enumerate(candidates)
        if usage.source == "langsmith_run"
        and _is_langsmith_llm_run(run)
        and not _is_missing_model(usage.model)
    ]
    used_langsmith_indexes: set[int] = set()
    consumed_candidate_indexes: set[int] = set()
    result: list[tuple[Any, ExtractedRunUsage]] = []

    for candidate_index, (run, usage) in enumerate(candidates):
        if _is_missing_model(usage.model) and not usage.deployment:
            match = _find_matching_known_usage(usage, langsmith_known, used_langsmith_indexes)
            if match is not None:
                index, known_run, known_usage = match
                used_langsmith_indexes.add(index)
                consumed_candidate_indexes.add(candidate_index)
                result.append((
                    known_run,
                    replace(
                        usage,
                        provider=known_usage.provider,
                        model=known_usage.model,
                        deployment=known_usage.deployment,
                    ),
                ))
                continue

    for index, run, usage in langsmith_known:
        if index not in used_langsmith_indexes:
            result.append((run, usage))

    for candidate_index, (run, usage) in enumerate(candidates):
        if candidate_index in consumed_candidate_indexes:
            continue
        if usage.source == "langsmith_run" and _is_langsmith_llm_run(run) and not _is_missing_model(usage.model):
            continue
        result.append((run, usage))

    return result


def _find_matching_known_usage(
    usage: ExtractedRunUsage,
    known_usages: list[tuple[int, Any, ExtractedRunUsage]],
    used_indexes: set[int],
) -> tuple[int, Any, ExtractedRunUsage] | None:
    for index, run, known in known_usages:
        if index in used_indexes:
            continue
        if (
            known.input_tokens == usage.input_tokens
            and known.output_tokens == usage.output_tokens
            and known.total_tokens == usage.total_tokens
        ):
            return index, run, known
    return None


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
    if payload.get("replace") is True:
        url = f"{url}?replace=true"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["x-service-token"] = token

    # The service token travels with the request, so the certificate is checked unless
    # PEERLIV_API_VERIFY_SSL=false says the API is local with a self-signed certificate.
    verify_ssl = os.getenv("PEERLIV_API_VERIFY_SSL", "true").strip().lower() != "false"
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
        "purpose": bucket.purpose,
        "rawProvider": _join_values(bucket.raw_providers),
        "normalizedProvider": bucket.provider,
        "rawModel": _join_values(bucket.raw_models),
        "normalizedModel": bucket.model,
        "runCount": bucket.run_count,
        "inputTokens": bucket.input_tokens,
        "outputTokens": bucket.output_tokens,
        "totalTokens": bucket.total_tokens,
        "costUsd": float(bucket.cost_usd.quantize(Decimal("0.000001"))),
        "missingUsageCount": bucket.missing_usage_count,
        "missingModelCount": bucket.missing_model_count,
        "missingPricingCount": bucket.missing_pricing_count,
        "unpricedInputTokens": bucket.unpriced_input_tokens,
        "unpricedOutputTokens": bucket.unpriced_output_tokens,
        "unpricedTotalTokens": bucket.unpriced_total_tokens,
        "unpricedRunCount": bucket.unpriced_run_count,
        "pricingMissing": bucket.missing_model_count > 0 or bucket.missing_pricing_count > 0,
    }


def _pricing_diagnostics(items: list[dict[str, Any]]) -> dict[str, Any]:
    missing_usage_count = sum(int(item.get("missingUsageCount") or 0) for item in items)
    missing_model_count = sum(int(item.get("missingModelCount") or 0) for item in items)
    missing_pricing_count = sum(int(item.get("missingPricingCount") or 0) for item in items)
    unpriced_input_tokens = sum(int(item.get("unpricedInputTokens") or 0) for item in items)
    unpriced_output_tokens = sum(int(item.get("unpricedOutputTokens") or 0) for item in items)
    unpriced_total_tokens = sum(int(item.get("unpricedTotalTokens") or 0) for item in items)
    unpriced_run_count = sum(int(item.get("unpricedRunCount") or 0) for item in items)
    warning = None
    if unpriced_total_tokens:
        warning = (
            f"{_format_compact_tokens(unpriced_total_tokens)} tokens could not be priced "
            "because model/provider mapping is missing."
        )

    return {
        "missingUsageCount": missing_usage_count,
        "missingModelCount": missing_model_count,
        "missingPricingCount": missing_pricing_count,
        "unpricedInputTokens": unpriced_input_tokens,
        "unpricedOutputTokens": unpriced_output_tokens,
        "unpricedTotalTokens": unpriced_total_tokens,
        "unpricedRunCount": unpriced_run_count,
        "pricingWarning": warning,
    }


def _resolution_payloads(
    resolved_counts: dict[str, ResolutionBucket],
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cost_by_agent: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for item in items:
        cost_by_agent[str(item.get("agent") or "")] += Decimal(str(item.get("costUsd") or "0"))

    payloads: list[dict[str, Any]] = []
    for agent, bucket in resolved_counts.items():
        definition = RESOLUTION_DEFINITIONS.get(agent)
        cost_per_resolved_usd = cost_per_resolved(cost_by_agent[agent], bucket.resolved_count)
        payloads.append(
            {
                "agent": agent,
                "resolvedCount": bucket.resolved_count,
                "unresolvedCount": bucket.unresolved_count,
                "totalCostUsd": float(cost_by_agent[agent].quantize(Decimal("0.000001"))),
                "costPerResolvedUsd": (
                    float(cost_per_resolved_usd.quantize(Decimal("0.000001")))
                    if cost_per_resolved_usd is not None
                    else None
                ),
                "resolutionDefinition": definition.definition if definition else "",
                "resolutionSignalSource": definition.signal_source if definition else "",
            }
        )
    return payloads


def _add_resolution_signal(bucket: ResolutionBucket, run: Any) -> None:
    if not _is_root_run(run):
        return

    resolved = _find_first(run, ("resolved",))
    if resolved is None:
        return

    reason = str(_find_first(run, ("resolutionReason", "resolution_reason")) or "").strip().lower()
    successful_reasons = {"grounded_context", "good_result", "successful_search", "useful_response"}
    if _bool(resolved) and reason in successful_reasons:
        bucket.resolved_count += 1
    else:
        bucket.unresolved_count += 1


def _is_resolution_only_root_run(run: Any, usage: Any) -> bool:
    return _is_root_run(run) and _find_first(run, ("resolved",)) is not None and usage.missing_usage


def _is_root_run(run: Any) -> bool:
    parent = _find_first_shallow(run, ("parent_run_id", "parent_run_ids", "parent_run", "parentRunId"))
    if parent:
        return False
    dotted_order = _find_first_shallow(run, ("dotted_order", "dottedOrder"))
    if isinstance(dotted_order, str) and "." in dotted_order:
        return False
    return True


def _is_langsmith_llm_run(run: Any) -> bool:
    run_type = str(_find_first_shallow(run, ("run_type", "runType")) or "").strip().lower()
    if run_type in {"llm", "chat_model"}:
        return True

    name = str(_find_first_shallow(run, ("name", "run_name", "runName")) or "").strip().lower()
    if name.startswith(("azure_openai:", "openai:", "anthropic:", "llm:")):
        return True

    return False


def _is_missing_model(model: str | None) -> bool:
    return not model or str(model).strip().lower() in {"unknown", "none", "null"}


def _format_compact_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    return str(tokens)


def _join_values(values: set[str]) -> str:
    cleaned = sorted({str(value).strip() for value in values if str(value).strip()})
    return ", ".join(cleaned[:5]) if cleaned else "unknown"


def _find_first(run: Any, keys: tuple[str, ...]) -> Any:
    candidates = [
        run,
        getattr(run, "extra", None),
        getattr(run, "metadata", None),
        _dict_get(run, "extra"),
        _dict_get(run, "metadata"),
    ]
    for candidate in candidates:
        found = _walk(candidate, keys)
        if found is not None:
            return found
    return None


def _find_first_shallow(run: Any, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if hasattr(run, key):
            return getattr(run, key)
        if isinstance(run, dict) and key in run:
            return run[key]
    return None


def _walk(value: Any, keys: tuple[str, ...]) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in keys:
            if key in value:
                return value[key]
        for child in value.values():
            found = _walk(child, keys)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _walk(child, keys)
            if found is not None:
                return found
    else:
        for key in keys:
            if hasattr(value, key):
                return getattr(value, key)
    return None


def _dict_get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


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
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Ask the backend to replace existing langsmith rollups for each day/agent before inserting.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    if args.from_day or args.to_day:
        from_day = _parse_day(args.from_day)
        to_day = _parse_day(args.to_day) if args.to_day else from_day
    else:
        from_day = to_day = _parse_day(args.day)

    payloads = build_rollup_payloads(from_day, to_day, agent=args.agent)
    if args.replace:
        for payload in payloads:
            payload["replace"] = True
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
