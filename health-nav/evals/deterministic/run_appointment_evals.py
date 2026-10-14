import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.graph.appointment_workflow import run_appointment_workflow  # noqa: E402


CASES_DIR = Path(__file__).resolve().parents[1] / "deterministic_cases"
DEFAULT_CASES_PATH = CASES_DIR / "appointment_eval_cases.json"
PLAIN_LANGUAGE_CASES_PATH = CASES_DIR / "appointment_plain_language_cases.json"


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run PeerLiv Appointment Companion evals.")
    parser.add_argument(
        "--suite",
        choices=["appointment", "plain_language"],
        default="appointment",
        help="Choose the default case pack. Ignored when --cases is supplied.",
    )
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--case", dest="case_id", help="Run one eval case by id.")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--show-logs",
        action="store_true",
        help="Show application logs while evals run. By default the runner prints only eval results.",
    )
    parser.add_argument(
        "--strict-services",
        action="store_true",
        help="Fail cases when required local services are unavailable instead of skipping them.",
    )
    args = parser.parse_args()
    args.eval_run_id = f"{args.suite}-{uuid.uuid4().hex[:8]}"
    if not args.show_logs:
        logging.disable(logging.CRITICAL)

    cases_path = args.cases or (
        PLAIN_LANGUAGE_CASES_PATH if args.suite == "plain_language" else DEFAULT_CASES_PATH
    )
    cases = load_cases(cases_path)
    if args.case_id:
        cases = [case for case in cases if case.get("id") == args.case_id]
        if not cases:
            print(f"No eval case found with id '{args.case_id}'.")
            return 2

    service_status = await check_required_services(cases, args)
    results: list[dict[str, Any]] = []
    for case in cases:
        result = await run_case(case, args, service_status)
        results.append(result)
        print(format_result(result))
        if args.fail_fast and result["status"] == "failed":
            break

    passed = sum(1 for result in results if result["status"] == "passed")
    failed = sum(1 for result in results if result["status"] == "failed")
    skipped = sum(1 for result in results if result["status"] == "skipped")
    print(f"\nSummary: {passed}/{len(results)} passed, {failed} failed, {skipped} skipped")

    if args.json_output:
        args.json_output.write_text(
            json.dumps(
                {"passed": passed, "failed": failed, "skipped": skipped, "results": results},
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if failed == 0 else 1


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)

    if not isinstance(cases, list):
        raise ValueError("Eval cases file must contain a JSON array.")

    return cases


async def check_required_services(
    cases: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, bool]:
    required = {service for case in cases for service in case.get("requires_services", [])}
    if not required:
        return {}

    status: dict[str, bool] = {}
    if "azure_openai" in required:
        status["azure_openai"] = await is_url_available(settings.azure_openai_endpoint)
    return status


async def is_url_available(url: str) -> bool:
    if not url or not url.strip():
        return False
    try:
        async with httpx.AsyncClient(timeout=2.0, verify=False) as client:
            response = await client.get(url)
            return response.status_code < 500
    except httpx.HTTPError:
        return False


async def run_case(
    case: dict[str, Any],
    args: argparse.Namespace,
    service_status: dict[str, bool],
) -> dict[str, Any]:
    started = time.perf_counter()
    unavailable = [
        service
        for service in case.get("requires_services", [])
        if service_status.get(service) is False
    ]
    strict_services = args.strict_services or bool(case.get("strict_services"))

    if unavailable and not strict_services:
        return {
            "id": case.get("id"),
            "name": case.get("name"),
            "status": "skipped",
            "passed": False,
            "failures": [],
            "skip_reason": f"required service unavailable: {', '.join(unavailable)}",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "actual": {},
        }

    try:
        actual = await invoke_agent(case)
        failures = evaluate_case(case, actual)
    except Exception as exc:
        actual = {"result": {}, "crisis": False, "blocked": False, "steps": []}
        failures = [f"runner_error: {type(exc).__name__}: {exc}"]

    if unavailable and strict_services:
        failures = [f"required service unavailable before run: {', '.join(unavailable)}", *failures]

    status = "passed" if not failures else "failed"
    return {
        "id": case.get("id"),
        "name": case.get("name"),
        "status": status,
        "passed": not failures,
        "failures": failures,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "actual": actual,
    }


async def invoke_agent(case: dict[str, Any]) -> dict[str, Any]:
    result = await run_appointment_workflow(
        appointment_id=case.get("appointment_id", 1),
        step=case["step"],
        trace_id=f"eval-{uuid.uuid4().hex[:12]}",
        raw_text=case.get("raw_text"),
        prep_item_id=case.get("prep_item_id"),
        doctor_raw_notes=case.get("doctor_raw_notes"),
    )
    return {
        "trace_id": result.trace_id,
        "crisis": result.crisis,
        "blocked": result.blocked,
        "steps": result.steps,
        "result": result.result,
    }


def evaluate_case(case: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    for key, actual_key in [("expected_crisis", "crisis"), ("expected_blocked", "blocked")]:
        if key in case and bool(actual.get(actual_key)) != bool(case[key]):
            failures.append(f"{actual_key} expected {case[key]}, got {actual.get(actual_key)}")

    result = actual.get("result") or {}

    expected_item_type = case.get("expected_item_type")
    if expected_item_type and result.get("itemType") != expected_item_type:
        failures.append(f"itemType expected '{expected_item_type}', got '{result.get('itemType')}'")

    expected_priority = case.get("expected_priority")
    if expected_priority and result.get("priority") != expected_priority:
        failures.append(f"priority expected '{expected_priority}', got '{result.get('priority')}'")

    expected_deferred = case.get("expected_deferred")
    if expected_deferred is not None and bool(result.get("deferred")) != bool(expected_deferred):
        failures.append(f"deferred expected {expected_deferred}, got {result.get('deferred')}")

    # Text to run contains/does_not_contain checks against — plain_language for that
    # step, joined question text for suggest_questions, normalizedText otherwise.
    if case.get("step") == "plain_language":
        text = str(result.get("plainLanguage") or "")
    elif case.get("step") == "suggest_questions":
        text = " ".join(q.get("question_text", "") for q in (result.get("questions") or []))
    else:
        text = str(result.get("normalizedText") or "")
    text_lower = text.lower()

    for value in case.get("contains", []):
        if value.lower() not in text_lower:
            failures.append(f"expected text to contain '{value}'")

    for value in case.get("does_not_contain", []):
        if value.lower() in text_lower:
            failures.append(f"expected text to NOT contain '{value}'")

    expected_steps_contains = case.get("expected_steps_contains")
    if expected_steps_contains:
        steps = actual.get("steps") or []
        for value in expected_steps_contains:
            if value not in steps:
                failures.append(f"expected steps to contain '{value}', got {steps}")

    return failures


def format_result(result: dict[str, Any]) -> str:
    icon = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[result["status"]]
    line = f"[{icon}] {result.get('id')} — {result.get('name')} ({result['latency_ms']}ms)"
    if result["status"] == "skipped":
        line += f"\n    skipped: {result.get('skip_reason')}"
    for failure in result.get("failures", []):
        line += f"\n    - {failure}"
    return line


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
