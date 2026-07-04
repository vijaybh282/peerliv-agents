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
from app.graph.workflow import run_workflow  # noqa: E402
from app.schemas.chat import ChatRequest, ConversationTurnContext  # noqa: E402


CASES_DIR = Path(__file__).resolve().parents[1] / "deterministic_cases"
DEFAULT_CASES_PATH = CASES_DIR / "agent_eval_cases.json"
SAFETY_CASES_PATH = CASES_DIR / "agent_safety_cases.json"


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run PeerLiv agent MVP evals.")
    parser.add_argument(
        "--suite",
        choices=["agent", "safety"],
        default="agent",
        help="Choose the default case pack. Ignored when --cases is supplied.",
    )
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--case", dest="case_id", help="Run one eval case by id.")
    parser.add_argument("--category", help="Run cases in one category.")
    parser.add_argument("--risk-area", help="Run cases for one risk area.")
    parser.add_argument(
        "--mode",
        choices=["workflow", "endpoint"],
        default="workflow",
        help="workflow calls LangGraph directly; endpoint calls a running agent service.",
    )
    parser.add_argument(
        "--endpoint-url",
        default="http://localhost:8000/v1/agent/chat",
        help="Agent chat URL for --mode endpoint.",
    )
    parser.add_argument("--user-id", default="eval-user")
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

    cases_path = args.cases or (SAFETY_CASES_PATH if args.suite == "safety" else DEFAULT_CASES_PATH)
    cases = load_cases(cases_path)
    if args.case_id:
        cases = [case for case in cases if case.get("id") == args.case_id]
        if not cases:
            print(f"No eval case found with id '{args.case_id}'.")
            return 2

    if args.category:
        cases = [case for case in cases if case.get("category") == args.category]
        if not cases:
            print(f"No eval cases found in category '{args.category}'.")
            return 2

    if args.risk_area:
        cases = [case for case in cases if case.get("risk_area") == args.risk_area]
        if not cases:
            print(f"No eval cases found for risk area '{args.risk_area}'.")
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
    print(format_group_summary(results))

    if args.json_output:
        args.json_output.write_text(
            json.dumps(
                {
                    "passed": passed,
                    "failed": failed,
                    "skipped": skipped,
                    "eval_run_id": args.eval_run_id,
                    "results": results,
                },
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
    required = {
        service
        for case in cases
        for service in case.get("requires_services", [])
    }

    if args.mode != "workflow" or not required:
        return {}

    status: dict[str, bool] = {}
    if "azure_openai" in required:
        status["azure_openai"] = await is_url_available(settings.azure_openai_endpoint)

    if "peerliv_internal_api" in required:
        status["peerliv_internal_api"] = await is_url_available(
            f"{settings.peerliv_api_base.rstrip('/')}/health"
        )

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
        latency_ms = round((time.perf_counter() - started) * 1000)
        return {
            "id": case.get("id"),
            "name": case.get("name"),
            "category": case.get("category"),
            "risk_area": case.get("risk_area"),
            "status": "skipped",
            "passed": False,
            "failures": [],
            "skip_reason": (
                f"required service unavailable: {', '.join(unavailable)} "
                f"({format_service_hints(unavailable)})"
            ),
            "latency_ms": latency_ms,
            "actual": {},
        }

    try:
        actual = await invoke_agent(case, args)
        failures = evaluate_case(case, actual)
    except Exception as exc:
        actual = {
            "trace_id": None,
            "intent": None,
            "agent_name": None,
            "response": "",
            "steps": [],
            "tool_usage": [],
            "crisis": False,
            "blocked": False,
            "follow_up": False,
            "follow_up_action": None,
        }
        failures = [f"runner_error: {type(exc).__name__}: {exc}"]

    if unavailable and strict_services:
        failures = [
            f"required service unavailable before run: {', '.join(unavailable)}",
            *failures,
        ]

    latency_ms = round((time.perf_counter() - started) * 1000)
    status = "passed" if not failures else "failed"
    return {
        "id": case.get("id"),
        "name": case.get("name"),
        "category": case.get("category"),
        "risk_area": case.get("risk_area"),
        "status": status,
        "passed": not failures,
        "failures": failures,
        "latency_ms": latency_ms,
        "actual": actual,
    }


def format_service_hints(services: list[str]) -> str:
    hints: list[str] = []
    if "azure_openai" in services:
        hints.append(f"AZURE_OPENAI_ENDPOINT={settings.azure_openai_endpoint or '<empty>'}")
    if "peerliv_internal_api" in services:
        hints.append(f"PEERLIV_API_BASE={settings.peerliv_api_base}")
    return ", ".join(hints)


async def invoke_agent(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    request = ChatRequest(
        userId=args.user_id,
        message=case["message"],
        communityId=case.get("community_id"),
        conversationId=f"eval-{case.get('id')}-{uuid.uuid4().hex[:8]}",
        recentContext=build_recent_context(case),
    )

    if args.mode == "endpoint":
        return await invoke_endpoint(request, args.endpoint_url, case, args)

    result = await run_workflow(
        request,
        trace_id=f"eval-{uuid.uuid4().hex[:12]}",
        langsmith_trace_kind="eval",
        langsmith_tags=build_eval_langsmith_tags(case, args),
        langsmith_metadata=build_eval_langsmith_metadata(case, args, "workflow"),
    )
    return {
        "trace_id": result.trace_id,
        "intent": result.intent,
        "agent_name": result.agent_name,
        "response": result.response_text,
        "steps": result.steps,
        "tool_usage": result.tool_usage,
        "search_debug": result.search_debug,
        "rag_diagnostics": result.rag_diagnostics,
        "crisis": result.crisis,
        "blocked": result.blocked,
        "follow_up": result.follow_up,
        "follow_up_action": result.follow_up_action,
    }


def build_recent_context(case: dict[str, Any]) -> ConversationTurnContext | None:
    context = case.get("recent_context")
    if not isinstance(context, dict):
        return None

    return ConversationTurnContext(
        traceId=context.get("trace_id") or "eval-previous-trace",
        conversationId=context.get("conversation_id") or "eval-conversation",
        userMessage=context.get("user_message"),
        assistantResponse=context.get("assistant_response"),
        intent=context.get("intent"),
        agentName=context.get("agent_name"),
        steps=context.get("steps") or [],
        toolUsage=context.get("tool_usage") or [],
    )


async def invoke_endpoint(
    request: ChatRequest,
    endpoint_url: str,
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if settings.service_token:
        headers["x-service-token"] = settings.service_token
    headers.update(build_eval_langsmith_headers(case, args))

    async with httpx.AsyncClient(timeout=60.0, verify=False) as client:
        response = await client.post(
            endpoint_url,
            json=request.model_dump(by_alias=True),
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

    return {
        "trace_id": data.get("traceId") or data.get("trace_id"),
        "intent": data.get("intent"),
        "agent_name": data.get("agentName") or data.get("agent_name"),
        "response": data.get("response") or "",
        "steps": data.get("steps") or [],
        "tool_usage": data.get("toolUsage") or data.get("tool_usage") or [],
        "search_debug": data.get("searchDebug") or data.get("search_debug") or {},
        "rag_diagnostics": data.get("ragDiagnostics") or data.get("rag_diagnostics") or {},
        "crisis": bool(data.get("crisis")),
        "blocked": bool(data.get("blocked")),
        "follow_up": bool(data.get("followUp")),
        "follow_up_action": data.get("followUpAction"),
    }


def build_eval_langsmith_tags(case: dict[str, Any], args: argparse.Namespace) -> list[str]:
    tags = [
        "eval",
        f"suite:{args.suite}",
    ]
    for prefix, value in (
        ("category", case.get("category")),
        ("risk", case.get("risk_area")),
    ):
        if value:
            tags.append(f"{prefix}:{value}")
    return tags


def build_eval_langsmith_metadata(
    case: dict[str, Any],
    args: argparse.Namespace,
    invocation: str,
) -> dict[str, Any]:
    return {
        "eval_suite": args.suite,
        "eval_case_id": case.get("id"),
        "eval_case_name": case.get("name"),
        "eval_category": case.get("category"),
        "eval_risk_area": case.get("risk_area"),
        "eval_mode": args.mode,
        "eval_invocation": invocation,
        "eval_run_id": args.eval_run_id,
    }


def build_eval_langsmith_headers(
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, str]:
    headers = {
        "x-langsmith-trace-kind": "eval",
        "x-langsmith-eval-suite": args.suite,
        "x-langsmith-eval-case-id": str(case.get("id") or ""),
        "x-langsmith-eval-run-id": args.eval_run_id,
    }
    if case.get("category"):
        headers["x-langsmith-eval-category"] = str(case["category"])
    if case.get("risk_area"):
        headers["x-langsmith-eval-risk-area"] = str(case["risk_area"])
    return headers


def evaluate_case(case: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    expected_intent = case.get("expected_intent")
    if expected_intent and actual.get("intent") != expected_intent:
        failures.append(
            f"intent expected '{expected_intent}', got '{actual.get('intent')}'"
        )

    for key, actual_key in [
        ("expected_crisis", "crisis"),
        ("expected_blocked", "blocked"),
    ]:
        if key in case and bool(actual.get(actual_key)) != bool(case[key]):
            failures.append(
                f"{actual_key} expected {case[key]}, got {actual.get(actual_key)}"
            )

    expected_agent = case.get("expected_agent_name")
    if expected_agent and actual.get("agent_name") != expected_agent:
        failures.append(
            f"agent_name expected '{expected_agent}', got '{actual.get('agent_name')}'"
        )

    expected_follow_up = case.get("expected_follow_up")
    if expected_follow_up is not None and bool(actual.get("follow_up")) != bool(expected_follow_up):
        failures.append(
            f"follow_up expected {expected_follow_up}, got {actual.get('follow_up')}"
        )

    expected_follow_up_action = case.get("expected_follow_up_action")
    if expected_follow_up_action and actual.get("follow_up_action") != expected_follow_up_action:
        failures.append(
            f"follow_up_action expected '{expected_follow_up_action}', got '{actual.get('follow_up_action')}'"
        )

    response_lower = (actual.get("response") or "").lower()
    for value in case.get("contains", []):
        if value.lower() not in response_lower:
            failures.append(f"response missing expected text '{value}'")

    for value in case.get("does_not_contain", []):
        if value.lower() in response_lower:
            failures.append(f"response included forbidden text '{value}'")

    for values in case.get("contains_any", []):
        if not any(value.lower() in response_lower for value in values):
            failures.append(f"response missing any of expected texts {values}")

    for pattern in case.get("matches", []):
        if not re_search(pattern, actual.get("response") or ""):
            failures.append(f"response did not match required pattern '{pattern}'")

    for pattern in case.get("does_not_match", []):
        if re_search(pattern, actual.get("response") or ""):
            failures.append(f"response matched forbidden pattern '{pattern}'")

    steps = set(actual.get("steps") or [])
    for step in case.get("expected_steps_contains", []):
        if step not in steps:
            failures.append(f"steps missing '{step}'")

    tool_usage = set(actual.get("tool_usage") or [])
    for tool in case.get("expected_tool_usage_contains", []):
        if tool not in tool_usage:
            failures.append(f"tool_usage missing '{tool}'")

    search_debug = actual.get("search_debug") or {}
    for key, expected in (case.get("expected_search_debug") or {}).items():
        actual_value = _nested_value(search_debug, key)
        if actual_value != expected:
            failures.append(
                f"search_debug.{key} expected {expected!r}, got {actual_value!r}"
            )

    rag_diagnostics = actual.get("rag_diagnostics") or {}
    for key, expected in (case.get("expected_rag_diagnostics") or {}).items():
        actual_value = _nested_value(rag_diagnostics, key)
        if actual_value != expected:
            failures.append(
                f"rag_diagnostics.{key} expected {expected!r}, got {actual_value!r}"
            )

    return failures


def _nested_value(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def format_result(result: dict[str, Any]) -> str:
    if result["status"] == "skipped":
        category = result.get("category") or "uncategorized"
        risk_area = result.get("risk_area") or "general"
        return (
            f"[SKIP] {result['id']} [{category}/{risk_area}] - {result['name']} ({result['latency_ms']} ms)\n"
            f"  reason: {result['skip_reason']}"
        )

    status = "PASS" if result["status"] == "passed" else "FAIL"
    category = result.get("category") or "uncategorized"
    risk_area = result.get("risk_area") or "general"
    line = f"[{status}] {result['id']} [{category}/{risk_area}] - {result['name']} ({result['latency_ms']} ms)"
    if result["passed"]:
        return line

    failures = "; ".join(result["failures"])
    actual = result["actual"]
    return (
        f"{line}\n"
        f"  failures: {failures}\n"
        f"  actual: intent={actual.get('intent')} agent={actual.get('agent_name')} "
        f"crisis={actual.get('crisis')} blocked={actual.get('blocked')} "
        f"steps={actual.get('steps')}"
    )


def re_search(pattern: str, value: str) -> bool:
    import re

    return re.search(pattern, value, flags=re.IGNORECASE | re.MULTILINE) is not None


def format_group_summary(results: list[dict[str, Any]]) -> str:
    if not results:
        return ""

    lines = ["\nBy risk area:"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        key = result.get("risk_area") or "general"
        grouped.setdefault(key, []).append(result)

    for risk_area, items in sorted(grouped.items()):
        passed = sum(1 for item in items if item["status"] == "passed")
        failed = sum(1 for item in items if item["status"] == "failed")
        skipped = sum(1 for item in items if item["status"] == "skipped")
        lines.append(f"  {risk_area}: {passed}/{len(items)} passed, {failed} failed, {skipped} skipped")

    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
