"""Compare privacy-safe aggregate telemetry from Azure Monitor and LangSmith."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


ALLOWED_SERVICE_KEYS = frozenset(
    {"service", "requestCount", "errorCount", "p95LatencyMs", "totalTokens"}
)
ALLOWED_TOP_LEVEL_KEYS = frozenset({"services", "windowStart", "windowEnd"})
PROHIBITED_KEYS = frozenset(
    {"traces", "runs", "items", "prompt", "response", "context", "userId", "traceId"}
)
SERVICE_NAME = re.compile(r"^[a-z0-9_.-]{1,64}$")


@dataclass(frozen=True)
class ParityThresholds:
    request_delta: float = 0.10
    error_rate_delta: float = 0.02
    latency_delta: float = 0.20
    token_delta: float = 0.10
    minimum_requests: int = 20


def load_summary(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("services"), list):
        raise ValueError("Parity input must contain a services array.")
    prohibited = PROHIBITED_KEYS.intersection(payload)
    if prohibited:
        raise ValueError(f"Trace-level parity data is prohibited: {', '.join(sorted(prohibited))}")
    unexpected_top_level = set(payload).difference(ALLOWED_TOP_LEVEL_KEYS)
    if unexpected_top_level:
        raise ValueError(f"Unexpected parity fields: {', '.join(sorted(unexpected_top_level))}")

    services: dict[str, dict[str, float]] = {}
    for row in payload["services"]:
        if not isinstance(row, Mapping):
            raise ValueError("Parity service entries must be objects.")
        unexpected = set(row).difference(ALLOWED_SERVICE_KEYS)
        if unexpected:
            raise ValueError(f"Unexpected parity fields: {', '.join(sorted(unexpected))}")
        service = str(row.get("service") or "").strip().lower()
        if not SERVICE_NAME.fullmatch(service) or service in services:
            raise ValueError("Each parity service must have a unique bounded name.")
        normalized = {
            "requestCount": _non_negative(row, "requestCount"),
            "errorCount": _non_negative(row, "errorCount"),
            "p95LatencyMs": _non_negative(row, "p95LatencyMs"),
            "totalTokens": _non_negative(row, "totalTokens", required=False),
        }
        if normalized["errorCount"] > normalized["requestCount"]:
            raise ValueError("errorCount cannot exceed requestCount.")
        services[service] = normalized
    if not services:
        raise ValueError("Parity input must contain at least one service.")
    return services


def _non_negative(row: Mapping[str, Any], key: str, *, required: bool = True) -> float:
    value = row.get(key)
    if value is None and not required:
        return 0.0
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{key} must be a non-negative number.")
    return float(value)


def relative_delta(left: float, right: float) -> float:
    denominator = max(abs(left), abs(right), 1.0)
    return abs(left - right) / denominator


def compare_summaries(
    azure: Mapping[str, Mapping[str, float]],
    langsmith: Mapping[str, Mapping[str, float]],
    thresholds: ParityThresholds = ParityThresholds(),
) -> dict[str, Any]:
    results = []
    all_services = sorted(set(azure).union(langsmith))
    for service in all_services:
        azure_row = azure.get(service)
        langsmith_row = langsmith.get(service)
        failures: list[str] = []
        if azure_row is None or langsmith_row is None:
            failures.append("service_missing_from_provider")
            results.append({"service": service, "status": "failed", "failures": failures})
            continue

        azure_requests = azure_row["requestCount"]
        langsmith_requests = langsmith_row["requestCount"]
        if min(azure_requests, langsmith_requests) < thresholds.minimum_requests:
            failures.append("insufficient_sample")
        if relative_delta(azure_requests, langsmith_requests) > thresholds.request_delta:
            failures.append("request_count_delta")

        azure_error_rate = azure_row["errorCount"] / max(azure_requests, 1.0)
        langsmith_error_rate = langsmith_row["errorCount"] / max(langsmith_requests, 1.0)
        if abs(azure_error_rate - langsmith_error_rate) > thresholds.error_rate_delta:
            failures.append("error_rate_delta")
        if relative_delta(azure_row["p95LatencyMs"], langsmith_row["p95LatencyMs"]) > thresholds.latency_delta:
            failures.append("p95_latency_delta")

        azure_tokens = azure_row.get("totalTokens", 0.0)
        langsmith_tokens = langsmith_row.get("totalTokens", 0.0)
        if azure_tokens or langsmith_tokens:
            if relative_delta(azure_tokens, langsmith_tokens) > thresholds.token_delta:
                failures.append("token_total_delta")

        results.append(
            {
                "service": service,
                "status": "failed" if failures else "passed",
                "failures": failures,
                "requestDelta": round(relative_delta(azure_requests, langsmith_requests), 6),
                "errorRateDelta": round(abs(azure_error_rate - langsmith_error_rate), 6),
                "p95LatencyDelta": round(
                    relative_delta(azure_row["p95LatencyMs"], langsmith_row["p95LatencyMs"]), 6
                ),
                "tokenDelta": round(relative_delta(azure_tokens, langsmith_tokens), 6),
            }
        )

    passed = bool(results) and all(row["status"] == "passed" for row in results)
    return {
        "status": "passed" if passed else "failed",
        "serviceCount": len(results),
        "passedServices": sum(row["status"] == "passed" for row in results),
        "services": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare aggregate Azure and LangSmith observability summaries.")
    parser.add_argument("--azure", type=Path, required=True)
    parser.add_argument("--langsmith", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--minimum-requests", type=int, default=20)
    args = parser.parse_args()

    report = compare_summaries(
        load_summary(args.azure),
        load_summary(args.langsmith),
        ParityThresholds(minimum_requests=max(1, args.minimum_requests)),
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
