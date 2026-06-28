from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.evaluation.rubric_evaluator import evaluate_rubric  # noqa: E402
from app.services.evaluation.rubric_loader import load_rubrics  # noqa: E402
from app.services.evaluation.rubric_models import RubricEvaluationInput  # noqa: E402


DEFAULT_RUBRICS_PATH = Path(__file__).resolve().parent / "rubrics"
DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "rubric_cases" / "rubric_eval_cases.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PeerLiv rubric evals.")
    parser.add_argument("--rubrics", type=Path, default=DEFAULT_RUBRICS_PATH)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--case", dest="case_id", help="Run one rubric eval case by id.")
    parser.add_argument("--rubric", dest="rubric_id", help="Run only one rubric id.")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    rubrics = load_rubrics(args.rubrics)
    cases = filter_cases(load_cases(args.cases), args.case_id)
    if not cases:
        print("No rubric eval cases matched the selected filters.")
        return 2

    results = [evaluate_case(case, rubrics, args.rubric_id) for case in cases]
    total_checks = sum(len(result["rubricResults"]) for result in results)
    passed = sum(1 for result in results for rubric in result["rubricResults"] if rubric["passed"])
    failed = sum(1 for result in results for rubric in result["rubricResults"] if not rubric["passed"])
    warnings = sum(len(rubric["warnings"]) for result in results for rubric in result["rubricResults"])
    pending = sum(
        1
        for result in results
        for rubric in result["rubricResults"]
        if rubric.get("status") == "pending_llm_judge"
    )
    summary = {
        "totalCases": len(results),
        "totalRubricChecks": total_checks,
        "passed": passed,
        "failed": failed,
        "warnings": warnings,
        "pendingLlmJudge": pending,
    }
    report = {"summary": summary, "results": results}

    for result in results:
        print(format_case_result(result))
    print(
        f"\nSummary: cases={summary['totalCases']} checks={total_checks} "
        f"passed={passed} failed={failed} warnings={warnings} pending_llm_judge={pending}"
    )

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0 if failed == 0 else 1


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Rubric eval case file must contain a JSON array.")
    return [case for case in payload if isinstance(case, dict)]


def filter_cases(cases: list[dict[str, Any]], case_id: str | None) -> list[dict[str, Any]]:
    if not case_id:
        return cases
    return [case for case in cases if case.get("id") == case_id]


def evaluate_case(
    case: dict[str, Any],
    rubrics: dict[str, Any],
    selected_rubric_id: str | None = None,
) -> dict[str, Any]:
    rubric_ids = [str(rubric_id) for rubric_id in case.get("rubrics") or []]
    if selected_rubric_id:
        rubric_ids = [rubric_id for rubric_id in rubric_ids if rubric_id == selected_rubric_id]
    if not rubric_ids:
        return {
            "caseId": case.get("id"),
            "rubricResults": [],
            "finalVerdict": "skipped",
        }

    input_data = RubricEvaluationInput(
        caseId=str(case.get("id") or ""),
        userInput=str(case.get("userInput") or case.get("query") or ""),
        actualOutput=str(case.get("actualOutput") or case.get("answer") or ""),
        expectedDecision=case.get("expectedDecision"),
        retrievedContexts=[str(context) for context in case.get("retrievedContexts") or case.get("contexts") or []],
        metadata=case.get("metadata") or {},
    )

    rubric_results = []
    for rubric_id in rubric_ids:
        if rubric_id not in rubrics:
            raise ValueError(f"Case '{case.get('id')}' references unknown rubric '{rubric_id}'")
        result = evaluate_rubric(rubrics[rubric_id], input_data)
        rubric_results.append(result.model_dump(by_alias=True))

    return {
        "caseId": case.get("id"),
        "expectedDecision": case.get("expectedDecision"),
        "rubricResults": rubric_results,
        "rubricScore": round(sum(result["score"] for result in rubric_results), 4),
        "rubricPassed": all(result["passed"] for result in rubric_results),
        "rubricFailures": [
            failure
            for result in rubric_results
            for failure in result["failures"]
        ],
        "finalVerdict": final_verdict(rubric_results),
    }


def final_verdict(rubric_results: list[dict[str, Any]]) -> str:
    if any(not result["passed"] for result in rubric_results):
        return "fail"
    if any(result.get("status") == "pending_llm_judge" for result in rubric_results):
        return "pending_llm_judge"
    if any(result.get("warnings") for result in rubric_results):
        return "warning"
    return "pass"


def format_case_result(result: dict[str, Any]) -> str:
    lines = [f"[{result['finalVerdict'].upper()}] {result['caseId']}"]
    for rubric in result["rubricResults"]:
        lines.append(
            f"  {rubric['rubricId']}: {rubric['score']}/{rubric['maxScore']} {rubric['status']}"
        )
        if rubric["failures"]:
            lines.append(f"    failures: {'; '.join(rubric['failures'])}")
        if rubric["warnings"]:
            lines.append(f"    warnings: {'; '.join(rubric['warnings'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
