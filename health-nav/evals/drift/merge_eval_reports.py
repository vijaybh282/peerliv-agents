from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge PeerLiv deterministic, retrieval, and rubric eval outputs.")
    parser.add_argument("--agent", type=Path)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reports = [load(path) for path in [args.agent, args.retrieval, args.rubric] if path and path.exists()]
    cases = []
    for report in reports:
        cases.extend(normalize_cases(report))

    payload = {
        "runId": f"merged_{uuid.uuid4().hex[:8]}",
        "generatedAtUtc": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "summary": {
            "totalCases": len(cases),
            "passed": sum(1 for case in cases if case.get("finalVerdict") in {"pass", "passed"}),
            "failed": sum(1 for case in cases if case.get("finalVerdict") in {"fail", "failed"}),
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Merged {len(cases)} eval cases into {args.output}")
    return 0


def load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def normalize_cases(report: dict[str, Any]) -> list[dict[str, Any]]:
    raw_cases = report.get("cases") or report.get("results") or []
    if not isinstance(raw_cases, list):
        return []
    return [normalize_case(case) for case in raw_cases if isinstance(case, dict)]


def normalize_case(case: dict[str, Any]) -> dict[str, Any]:
    actual = case.get("actual") if isinstance(case.get("actual"), dict) else {}
    return {
        **case,
        "caseId": case.get("caseId") or case.get("id"),
        "userInput": case.get("userInput") or case.get("query") or case.get("message") or case.get("name"),
        "finalVerdict": case.get("finalVerdict") or case.get("status"),
        "traceId": case.get("traceId") or case.get("trace_id") or actual.get("trace_id"),
        "latencyMs": case.get("latencyMs") or case.get("latency_ms"),
        "ragas": case.get("ragas") or case.get("ragas_scores"),
        "rubricResults": case.get("rubricResults") or case.get("rubric_results") or [],
    }


if __name__ == "__main__":
    raise SystemExit(main())
