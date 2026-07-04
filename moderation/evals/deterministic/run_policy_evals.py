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

from app.nodes import make_decision as decision_node
from app.nodes.classify import _heuristic_classification
from app.nodes.format_output import format_output
from app.nodes.make_decision import make_decision
from app.schemas.state import AuthorContext, ModerationState


DEFAULT_CASES = ROOT / "evals" / "deterministic_cases" / "moderation_policy_cases.json"
DEFAULT_OUTPUT = ROOT / "reports" / "deterministic" / "moderation_policy_results.json"


def _load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list of eval cases in {path}")
    return payload


def _state_from_case(case: dict[str, Any]) -> ModerationState:
    input_payload = dict(case["input"])
    author_payload = case.get("author_context")
    return ModerationState(
        title=input_payload.get("title"),
        body=input_payload["body"],
        community_name=input_payload["community_name"],
        content_type=input_payload["content_type"],
        content_id=input_payload.get("content_id"),
        author_user_id=input_payload.get("author_user_id"),
        trace_id=input_payload.get("trace_id"),
        author_context=AuthorContext(**author_payload) if author_payload else AuthorContext(),
    )


def _classification_values(classification: Any) -> dict[str, float]:
    if hasattr(classification, "model_dump"):
        return classification.model_dump()
    return classification.dict()


async def _raise_decision_llm(*_: Any, **__: Any) -> dict:
    raise RuntimeError("forced decision LLM failure for deterministic eval")


def _mock_decision_llm(payload: dict[str, Any]):
    async def _run(*_: Any, **__: Any) -> dict:
        return payload

    return _run


async def _run_decision(
    state: ModerationState,
    force_llm_failure: bool,
    mock_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    original = decision_node._run_decision_llm
    if force_llm_failure:
        decision_node._run_decision_llm = _raise_decision_llm
    elif mock_payload is not None:
        decision_node._run_decision_llm = _mock_decision_llm(mock_payload)
    try:
        decision_result = await make_decision(state)
    finally:
        decision_node._run_decision_llm = original

    state_after_decision = state.model_copy(update=decision_result)
    output_result = await format_output(state_after_decision)
    return {**decision_result, **output_result}


def _check_min_scores(case: dict[str, Any], scores: dict[str, float], failures: list[str]) -> None:
    for field, minimum in (case.get("expected_classification_min") or {}).items():
        actual = float(scores.get(field, 0.0) or 0.0)
        if actual < float(minimum):
            failures.append(f"{field}={actual:.2f} below expected minimum {float(minimum):.2f}")


def _check_decision(case: dict[str, Any], decision: dict[str, Any], failures: list[str]) -> None:
    expected_decision = case.get("expected_decision")
    if expected_decision and decision.get("decision") != expected_decision:
        failures.append(f"decision={decision.get('decision')} expected {expected_decision}")

    expected_dimensions = set(case.get("expected_dimensions") or [])
    actual_dimensions = set(decision.get("dimensions_flagged") or [])
    missing_dimensions = sorted(expected_dimensions - actual_dimensions)
    unexpected_dimensions = sorted(actual_dimensions - expected_dimensions)
    if missing_dimensions:
        failures.append(f"missing dimensions: {', '.join(missing_dimensions)}")
    if unexpected_dimensions:
        failures.append(f"unexpected dimensions: {', '.join(unexpected_dimensions)}")

    if case.get("expect_author_message") and not decision.get("author_message"):
        failures.append("expected author_message")
    if case.get("expect_escalation_note") and not decision.get("escalation_note"):
        failures.append("expected escalation_note")


async def _evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    state = _state_from_case(case)
    classification = _heuristic_classification(state)
    state = state.model_copy(update={"classification": classification})
    scores = _classification_values(classification)
    decision = await _run_decision(
        state,
        bool(case.get("force_decision_llm_failure")),
        case.get("mock_decision_llm_payload"),
    )

    failures: list[str] = []
    _check_min_scores(case, scores, failures)
    _check_decision(case, decision, failures)

    return {
        "id": case["id"],
        "description": case.get("description", ""),
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "classification": scores,
        "decision": {
            "decision": decision.get("decision"),
            "confidence": decision.get("confidence"),
            "dimensions_flagged": decision.get("dimensions_flagged") or [],
            "reason": decision.get("reason"),
            "has_author_message": bool(decision.get("author_message")),
            "has_escalation_note": bool(decision.get("escalation_note")),
            "routing": decision.get("routing") or {},
        },
    }


async def _run(cases_path: Path, output_path: Path) -> dict[str, Any]:
    cases = _load_cases(cases_path)
    results = [await _evaluate_case(case) for case in cases]
    passed = sum(1 for result in results if result["status"] == "passed")
    failed = len(results) - passed
    try:
        cases_label = str(cases_path.resolve().relative_to(ROOT))
    except ValueError:
        cases_label = str(cases_path)
    report = {
        "suite": "moderation_deterministic_policy",
        "cases_path": cases_label,
        "total": len(results),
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
    parser = argparse.ArgumentParser(description="Run deterministic moderation policy evals.")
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
