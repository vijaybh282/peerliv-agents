from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.evaluation_telemetry import record_drift_summary, record_evaluation_summary
from shared.observability import configure_azure_observability, flush_azure_observability


def load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish aggregate PeerLiv evaluation telemetry to Azure Monitor.")
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--drift-report", type=Path)
    parser.add_argument("--suite", default="ci")
    args = parser.parse_args()

    configured = configure_azure_observability("peerliv-evaluation-runner")
    if not configured.configured:
        print(f"Azure evaluation telemetry skipped: {configured.reason}")
        return 0

    published = 0
    for path in args.report:
        if path.exists():
            record_evaluation_summary(load(path), args.suite)
            published += 1
    if args.drift_report and args.drift_report.exists():
        record_drift_summary(load(args.drift_report))
        published += 1
    flush_azure_observability()
    print(f"Published {published} aggregate evaluation report(s) to Azure Monitor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
