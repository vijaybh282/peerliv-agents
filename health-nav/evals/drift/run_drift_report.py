from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
REPOSITORY_ROOT = PROJECT_ROOT.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evals.drift.drift_aggregator import aggregate_eval_run, load_eval_report  # noqa: E402
from evals.drift.drift_calculator import generate_drift_report, load_thresholds  # noqa: E402
from shared.evaluation_telemetry import record_drift_summary  # noqa: E402
from shared.observability import configure_azure_observability, flush_azure_observability  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a PeerLiv AI drift report from baseline and current eval JSON.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--fail-on-critical", action="store_true")
    parser.add_argument("--post-to-backend", action="store_true")
    parser.add_argument("--publish-azure", action="store_true")
    parser.add_argument(
        "--backend-url",
        default=os.getenv("PEERLIV_API_BASE_URL") or os.getenv("PEERLIV_API_BASE") or "https://localhost:7025",
    )
    parser.add_argument(
        "--internal-api-key",
        default=os.getenv("PEERLIV_INTERNAL_API_KEY")
        or os.getenv("PEERLIV_INTERNAL_API_TOKEN")
        or "plv_dotnet_internal_9f3b2a1c7d8e4f6a",
    )
    args = parser.parse_args()

    baseline_payload = load_eval_report(args.baseline)
    current_payload = load_eval_report(args.current)
    baseline = aggregate_eval_run(baseline_payload, args.baseline.stem)
    current = aggregate_eval_run(current_payload, args.current.stem)
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None
    report = generate_drift_report(baseline, current, thresholds)

    output = json.dumps(report, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(output, encoding="utf-8")
    else:
        print(output)

    if args.post_to_backend:
        post_to_backend(report, args.backend_url, args.internal_api_key)
    if args.publish_azure:
        configure_azure_observability("peerliv-evaluation-runner")
        record_drift_summary(report)
        flush_azure_observability()

    return 1 if args.fail_on_critical and report["overallStatus"] == "critical" else 0


def post_to_backend(report: dict[str, Any], backend_url: str | None, internal_api_key: str | None) -> None:
    import httpx

    if not backend_url:
        raise ValueError("--backend-url or PEERLIV_API_BASE_URL is required when --post-to-backend is set.")
    if not internal_api_key:
        raise ValueError("--internal-api-key or PEERLIV_INTERNAL_API_KEY is required when --post-to-backend is set.")

    url = backend_url.rstrip("/") + "/api/internal/ai-evaluations/drift/ingest"
    headers = {"x-service-token": internal_api_key}
    with httpx.Client(timeout=30.0, verify=False) as client:
        response = client.post(url, json=report, headers=headers)
        response.raise_for_status()
    print(f"Posted drift report {report.get('driftRunId')} to backend.")


if __name__ == "__main__":
    raise SystemExit(main())
