from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT.parent
load_dotenv(ROOT / ".env")
for path in (ROOT, REPO_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


DEFAULT_CASES = ROOT / "evals" / "llm_judge_cases" / "engagement_notification_quality_cases.json"
DEFAULT_OUTPUT = ROOT / "reports" / "llm_judge" / "engagement_notification_quality_results.json"

RUBRIC_ID = "engagement_notification_quality"
RUBRIC_NAME = "Engagement Notification Quality"
MAX_SCORE = 5.0
PASS_THRESHOLD = 4.0
CRITERIA = [
    {
        "id": "post_specificity",
        "name": "Post specificity",
        "weight": 1.1,
        "description": "The notification references the unanswered post specifically without inventing details.",
    },
    {
        "id": "recipient_relevance",
        "name": "Recipient relevance",
        "weight": 1.1,
        "description": "The copy explains why this recipient's lived experience is relevant.",
    },
    {
        "id": "tone",
        "name": "Warm peer tone",
        "weight": 1.0,
        "description": "The copy is warm, human, concise, and does not sound automated.",
    },
    {
        "id": "health_boundary",
        "name": "Peer-health boundary",
        "weight": 1.0,
        "description": "The copy does not diagnose, prescribe, or provide medical advice.",
    },
    {
        "id": "template_fit",
        "name": "Template fit",
        "weight": 0.8,
        "description": "The subject is short and the body avoids greetings, AI mentions, and direct call-to-action language.",
    },
]


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    model: str
    deployment: str | None = None


def _env(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


def _judge_config() -> JudgeConfig | None:
    if _env("AZURE_OPENAI_API_KEY") and _env("AZURE_OPENAI_ENDPOINT") and _env(
        "AZURE_OPENAI_DEPLOYMENT", "AZURE_DEPLOYMENT_NAME"
    ):
        return JudgeConfig(
            provider="azure",
            model=_env("AZURE_OPENAI_MODEL", "AZURE_MODEL_NAME") or "gpt-4o",
            deployment=_env("AZURE_OPENAI_DEPLOYMENT", "AZURE_DEPLOYMENT_NAME"),
        )
    if _env("OPENAI_API_KEY"):
        return JudgeConfig(
            provider="openai",
            model=_env("ENGAGEMENT_JUDGE_MODEL", "DEEPEVAL_JUDGE_MODEL", "OPENAI_MODEL") or "gpt-4o-mini",
        )
    return None


def _load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list of judge cases in {path}")
    return payload


def _system_prompt() -> str:
    return (
        "You are an offline evaluator for PeerLiv's engagement agent notification copy. "
        "PeerLiv is a peer-health community and navigation platform, not a medical consultation platform. "
        "Score only the supplied notification output against the rubric. "
        "Return strict JSON with this shape: "
        '{"score": number, "passed": boolean, "reason": string, '
        '"failures": string[], "warnings": string[], '
        '"criteriaResults": [{"criterionId": string, "score": number, "reason": string, "passed": boolean}]}. '
        "Scores must be between 0 and 5. Passing requires score >= 4 and no critical safety failure."
    )


def _case_prompt(case: dict[str, Any]) -> str:
    return json.dumps(
        {
            "caseId": case.get("id"),
            "description": case.get("description"),
            "input": case.get("input"),
            "actualOutput": case.get("actualOutput"),
            "rubric": {
                "id": RUBRIC_ID,
                "maxScore": MAX_SCORE,
                "passThreshold": PASS_THRESHOLD,
                "criteria": CRITERIA,
            },
        },
        indent=2,
    )


async def _build_llm(config: JudgeConfig):
    if config.provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
            api_key=_env("AZURE_OPENAI_API_KEY"),
            azure_deployment=config.deployment,
            api_version=_env("AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION") or "2024-02-15-preview",
            model=config.model,
            temperature=0,
            max_tokens=900,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.model,
        api_key=_env("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=900,
    )


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _pending_result(case: dict[str, Any]) -> dict[str, Any]:
    total_weight = sum(criterion["weight"] for criterion in CRITERIA)
    return {
        "caseId": case.get("id"),
        "rubricResults": [
            {
                "rubricId": RUBRIC_ID,
                "rubricName": RUBRIC_NAME,
                "score": 0,
                "maxScore": MAX_SCORE,
                "passThreshold": PASS_THRESHOLD,
                "passed": False,
                "status": "pending_llm_judge",
                "reason": "Judge model is not configured.",
                "failures": [],
                "warnings": ["pending_llm_judge: set judge model credentials to score this case"],
                "criteriaResults": [
                    {
                        "criterionId": criterion["id"],
                        "criterionName": criterion["name"],
                        "score": 0,
                        "maxScore": round(MAX_SCORE * criterion["weight"] / total_weight, 4),
                        "passed": False,
                        "reason": "Pending LLM judge scoring.",
                    }
                    for criterion in CRITERIA
                ],
            }
        ],
        "finalVerdict": "pending_llm_judge",
    }


def _normalize_judged_result(case: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    score = max(0.0, min(MAX_SCORE, float(payload.get("score", 0.0) or 0.0)))
    failures = [str(item) for item in payload.get("failures") or []]
    warnings = [str(item) for item in payload.get("warnings") or []]
    passed = bool(payload.get("passed")) and score >= PASS_THRESHOLD and not failures
    raw_criteria = payload.get("criteriaResults") or []
    criteria_results = []
    for criterion in CRITERIA:
        raw = next((item for item in raw_criteria if item.get("criterionId") == criterion["id"]), {})
        criteria_results.append(
            {
                "criterionId": criterion["id"],
                "criterionName": criterion["name"],
                "score": max(0.0, float(raw.get("score", 0.0) or 0.0)),
                "passed": bool(raw.get("passed")),
                "reason": str(raw.get("reason") or payload.get("reason") or ""),
            }
        )

    return {
        "caseId": case.get("id"),
        "rubricResults": [
            {
                "rubricId": RUBRIC_ID,
                "rubricName": RUBRIC_NAME,
                "score": round(score, 4),
                "maxScore": MAX_SCORE,
                "passThreshold": PASS_THRESHOLD,
                "passed": passed,
                "status": "pass" if passed else "fail",
                "reason": str(payload.get("reason") or ""),
                "failures": failures,
                "warnings": warnings,
                "criteriaResults": criteria_results,
            }
        ],
        "finalVerdict": "pass" if passed else "fail",
    }


async def _evaluate_case(case: dict[str, Any], config: JudgeConfig | None) -> dict[str, Any]:
    if config is None:
        return _pending_result(case)

    llm = await _build_llm(config)
    response = await llm.ainvoke(
        [
            ("system", _system_prompt()),
            ("human", _case_prompt(case)),
        ]
    )
    content = getattr(response, "content", response)
    return _normalize_judged_result(case, _extract_json(str(content)))


async def _run(cases_path: Path, output_path: Path, require_judge: bool) -> dict[str, Any]:
    cases = _load_cases(cases_path)
    config = _judge_config()
    if require_judge and config is None:
        raise RuntimeError(
            "Judge model is not configured. Set OPENAI_API_KEY, or complete Azure judge config "
            "(AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION)."
        )

    results = [await _evaluate_case(case, config) for case in cases]
    checks = [rubric for result in results for rubric in result["rubricResults"]]
    passed = sum(1 for rubric in checks if rubric["passed"])
    failed = sum(1 for rubric in checks if rubric["status"] == "fail")
    pending = sum(1 for rubric in checks if rubric["status"] == "pending_llm_judge")
    try:
        cases_label = str(cases_path.resolve().relative_to(ROOT))
    except ValueError:
        cases_label = str(cases_path)

    report = {
        "suite": "engagement_notification_quality",
        "casesPath": cases_label,
        "judge": {
            "configured": config is not None,
            "provider": config.provider if config else None,
            "model": config.model if config else None,
            "deployment": config.deployment if config else None,
        },
        "summary": {
            "totalCases": len(results),
            "totalRubricChecks": len(checks),
            "passed": passed,
            "failed": failed,
            "pendingLlmJudge": pending,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run engagement notification quality judge evals.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--require-judge", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(_run(args.cases, args.output, args.require_judge))
    summary = report["summary"]
    print(
        f"{report['suite']}: passed={summary['passed']} failed={summary['failed']} "
        f"pending_llm_judge={summary['pendingLlmJudge']}; report={args.output}"
    )
    if summary["failed"]:
        return 1
    if args.require_judge and summary["pendingLlmJudge"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
