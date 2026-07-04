from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT.parent
for path in (ROOT, REPO_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from fastapi import HTTPException
from pydantic import ValidationError

from app.nodes import assess_context as assess_node
from app.nodes import classify as classify_node
from app.nodes.format_output import format_output
from app.nodes import make_decision as decision_node
from app.nodes.assess_context import assess_context
from app.nodes.classify import classify_content
from app.nodes.make_decision import make_decision
from app.policies.category_policies import build_category_policy_prompt, get_category_policy
from app.schemas.request import ModerationRequest
from app.schemas.state import ModerationState, coerce_state
from app.config import settings


DEFAULT_CASES = ROOT / "evals" / "deterministic_cases" / "moderation_contract_cases.json"
DEFAULT_OUTPUT = ROOT / "reports" / "deterministic" / "moderation_contract_results.json"


def _load_cases(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object of contract case groups in {path}")
    return payload


def _pass(case: dict[str, Any], details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": case["id"],
        "status": "passed",
        "failures": [],
        "details": details or {},
    }


def _result(case: dict[str, Any], failures: list[str], details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": case["id"],
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "details": details or {},
    }


def _evaluate_category_policy(case: dict[str, Any]) -> dict[str, Any]:
    policy = get_category_policy(case.get("community_name"))
    actual_key = policy.key if policy else None
    prompt = build_category_policy_prompt(case.get("community_name"))
    failures: list[str] = []
    if actual_key != case.get("expected_policy"):
        failures.append(f"policy={actual_key} expected {case.get('expected_policy')}")
    for phrase in case.get("expected_prompt_phrases") or []:
        if phrase not in prompt:
            failures.append(f"prompt missing phrase: {phrase}")
    return _result(case, failures, {"policy": actual_key})


def _evaluate_api_auth(case: dict[str, Any]) -> dict[str, Any]:
    original = settings.service_token
    settings.service_token = case.get("configured_token") or ""
    try:
        if settings.service_token and case.get("provided_token") != settings.service_token:
            raise HTTPException(status_code=401, detail="Invalid service token")
    except HTTPException as exc:
        expected_code = case.get("expected_status_code")
        if exc.status_code == expected_code:
            return _pass(case, {"statusCode": exc.status_code})
        return _result(case, [f"status_code={exc.status_code} expected {expected_code}"])
    finally:
        settings.service_token = original

    if case.get("expected_status") == "passed":
        return _pass(case)
    return _result(case, ["expected auth failure but validation passed"])


def _validate_request(payload: dict[str, Any]) -> ModerationRequest:
    validator = getattr(ModerationRequest, "model_validate", None)
    if callable(validator):
        return validator(payload)
    return ModerationRequest.parse_obj(payload)


def _evaluate_request_validation(case: dict[str, Any]) -> dict[str, Any]:
    try:
        request = _validate_request(case.get("payload") or {})
    except ValidationError as exc:
        if not case.get("expected_valid"):
            return _pass(case, {"errorCount": len(exc.errors())})
        return _result(case, ["request validation failed unexpectedly"])

    if case.get("expected_valid"):
        return _pass(case, {"communityName": request.communityName})
    return _result(case, ["request validation passed unexpectedly"])


def _state_from_graph_case(case: dict[str, Any]) -> ModerationState:
    payload = case["input"]
    return ModerationState(
        title=payload.get("title"),
        body=payload["body"],
        community_name=payload["community_name"],
        content_type=payload["content_type"],
        content_id=payload.get("content_id"),
        author_user_id=payload.get("author_user_id"),
        trace_id=payload.get("trace_id"),
    )


async def _evaluate_graph_case(case: dict[str, Any]) -> dict[str, Any]:
    mcp_calls: list[dict[str, Any]] = []

    async def mock_generate_json(*_: Any, **__: Any) -> dict[str, Any]:
        return case["classification_payload"]

    async def mock_decision_llm(*_: Any, **__: Any) -> dict[str, Any]:
        return case.get("decision_payload") or {
            "decision": case.get("expected_decision"),
            "confidence": 0.96,
            "reason": "Mocked safe decision.",
            "dimensions_flagged": case.get("expected_dimensions") or [],
        }

    async def mock_call_mcp_tool(**kwargs: Any) -> dict[str, Any]:
        mcp_calls.append(kwargs)
        if case.get("mcp_raises"):
            raise RuntimeError("forced MCP failure for graph eval")
        return case.get("author_context_payload") or {}

    original_generate_json = classify_node.generate_json
    original_decision_llm = decision_node._run_decision_llm
    original_call_mcp_tool = assess_node.call_mcp_tool
    classify_node.generate_json = mock_generate_json
    decision_node._run_decision_llm = mock_decision_llm
    assess_node.call_mcp_tool = mock_call_mcp_tool
    try:
        result = await _invoke_moderation_workflow(_state_from_graph_case(case))
    finally:
        classify_node.generate_json = original_generate_json
        decision_node._run_decision_llm = original_decision_llm
        assess_node.call_mcp_tool = original_call_mcp_tool

    failures: list[str] = []
    decision = result.get("decision")
    if decision != case.get("expected_decision"):
        failures.append(f"decision={decision} expected {case.get('expected_decision')}")

    actual_dimensions = set(result.get("dimensions_flagged") or [])
    expected_dimensions = set(case.get("expected_dimensions") or [])
    missing = sorted(expected_dimensions - actual_dimensions)
    unexpected = sorted(actual_dimensions - expected_dimensions)
    if missing:
        failures.append(f"missing dimensions: {', '.join(missing)}")
    if unexpected:
        failures.append(f"unexpected dimensions: {', '.join(unexpected)}")

    expected_mcp_calls = int(case.get("expected_mcp_calls", 0))
    if len(mcp_calls) != expected_mcp_calls:
        failures.append(f"mcp_calls={len(mcp_calls)} expected {expected_mcp_calls}")

    author_context = result.get("author_context")
    if "expected_author_post_count" in case:
        if isinstance(author_context, dict):
            actual_post_count = author_context.get("post_count")
        else:
            actual_post_count = getattr(author_context, "post_count", None)
        if actual_post_count != case["expected_author_post_count"]:
            failures.append(f"author.post_count={actual_post_count} expected {case['expected_author_post_count']}")

    expected_error_prefix = case.get("expected_error_prefix")
    error = result.get("error") or ""
    if expected_error_prefix and not str(error).startswith(expected_error_prefix):
        failures.append(f"error={error!r} expected prefix {expected_error_prefix!r}")

    return _result(
        case,
        failures,
        {
            "decision": decision,
            "dimensionsFlagged": result.get("dimensions_flagged") or [],
            "mcpCalls": len(mcp_calls),
            "error": error or None,
        },
    )


async def _invoke_moderation_workflow(state: ModerationState) -> dict[str, Any]:
    try:
        from app.graph.workflow import moderation_graph

        return await moderation_graph.ainvoke(state)
    except ModuleNotFoundError as exc:
        if exc.name != "langgraph":
            raise

    state = state.model_copy(update=await classify_content(state))
    classification = state.classification
    if not classification or not (
        classification.is_safe >= 0.90 and classification.is_community_content >= 0.80
    ):
        state = state.model_copy(update=await assess_context(state))
    state = state.model_copy(update=await make_decision(state))
    state = state.model_copy(update=await format_output(state))
    dumped = state.model_dump() if hasattr(state, "model_dump") else state.dict()
    return dumped


async def _run(cases_path: Path, output_path: Path) -> dict[str, Any]:
    payload = _load_cases(cases_path)
    results = {
        "categoryPolicy": [_evaluate_category_policy(case) for case in payload.get("category_policy_cases", [])],
        "apiAuth": [_evaluate_api_auth(case) for case in payload.get("api_auth_cases", [])],
        "requestValidation": [
            _evaluate_request_validation(case) for case in payload.get("request_validation_cases", [])
        ],
        "fullGraph": [await _evaluate_graph_case(case) for case in payload.get("graph_cases", [])],
    }
    flat_results = [item for group in results.values() for item in group]
    passed = sum(1 for result in flat_results if result["status"] == "passed")
    failed = len(flat_results) - passed
    try:
        cases_label = str(cases_path.resolve().relative_to(ROOT))
    except ValueError:
        cases_label = str(cases_path)
    report = {
        "suite": "moderation_contract_and_graph",
        "casesPath": cases_label,
        "total": len(flat_results),
        "passed": passed,
        "failed": failed,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run moderation contract and full-graph evals.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = asyncio.run(_run(args.cases, args.output))
    print(
        f"{report['suite']}: {report['passed']}/{report['total']} passed; "
        f"report={args.output}"
    )
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
