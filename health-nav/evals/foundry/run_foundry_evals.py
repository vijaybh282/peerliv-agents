from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable


DEFAULT_CASES = Path(__file__).resolve().parents[1] / "ragas_cases" / "retrieval_ragas_cases.json"
DEFAULT_METRICS = ("groundedness", "relevance", "coherence")
APPROVAL_TAG = "foundry_approved"
PROHIBITED_METADATA = frozenset(
    {
        "source_trace_id",
        "sourceTraceId",
        "conversation_id",
        "conversationId",
        "user_id",
        "userId",
    }
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_JWT = re.compile(r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/\-=]+")
_SECRET = re.compile(r"(?i)(api[_ -]?key|password|sharedaccesskey|instrumentationkey)\s*[:=]")


def load_approved_cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError("Foundry evaluation input must be a curated JSON array.")
    approved = []
    for case in payload:
        if not isinstance(case, dict):
            raise ValueError("Foundry evaluation cases must be JSON objects.")
        if APPROVAL_TAG not in set(case.get("tags") or []):
            continue
        validate_case_privacy(case)
        if not case.get("contexts"):
            continue
        approved.append(case)
    if not approved:
        raise ValueError(f"No with-context cases tagged '{APPROVAL_TAG}' were found.")
    return approved


def validate_case_privacy(case: dict[str, Any]) -> None:
    present = sorted(key for key in PROHIBITED_METADATA if case.get(key) not in (None, "", []))
    if present:
        raise ValueError(f"Trace-derived metadata is prohibited in Foundry evaluation input: {', '.join(present)}")
    for field in ("query", "answer", "reference"):
        _validate_text(field, case.get(field))
    for index, context in enumerate(case.get("contexts") or []):
        _validate_text(f"contexts[{index}]", context)


def _validate_text(field: str, value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    if _EMAIL.search(value) or _JWT.search(value) or _BEARER.search(value) or _SECRET.search(value):
        raise ValueError(f"Sensitive content detected in Foundry evaluation field '{field}'.")


def foundry_rows(cases: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "query": case["query"],
            "response": case.get("answer") or "",
            "context": "\n\n".join(str(item) for item in case.get("contexts") or []),
            "ground_truth": case.get("reference") or "",
        }
        for case in cases
    ]


def write_jsonl(rows: list[dict[str, str]], path: Path) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")


def model_config_from_environment() -> dict[str, str]:
    required = {
        "azure_endpoint": os.getenv("AZURE_OPENAI_ENDPOINT", "").strip(),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
        "azure_deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip(),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "").strip(),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing Foundry judge model configuration: {', '.join(missing)}")
    return required


def project_endpoint_from_environment() -> str:
    endpoint = os.getenv("AZURE_AI_PROJECT_ENDPOINT", "").strip()
    if not endpoint.startswith("https://") or "/api/projects/" not in endpoint:
        raise ValueError("AZURE_AI_PROJECT_ENDPOINT must be a Foundry project endpoint.")
    return endpoint


def run_foundry_evaluation(
    cases: list[dict[str, Any]],
    *,
    evaluation_name: str,
    environment: str,
    output_path: Path,
    evaluate_fn: Callable[..., Any] | None = None,
) -> Any:
    if environment.lower() in {"prod", "production"}:
        raise ValueError("Phase 4 Foundry evaluations are dev-only until explicit production approval.")
    if evaluate_fn is None:
        from azure.ai.evaluation import CoherenceEvaluator, GroundednessEvaluator, RelevanceEvaluator, evaluate

        model_config = model_config_from_environment()
        evaluators = {
            "groundedness": GroundednessEvaluator(model_config),
            "relevance": RelevanceEvaluator(model_config),
            "coherence": CoherenceEvaluator(model_config),
        }
        evaluate_fn = evaluate
    else:
        model_config_from_environment()
        evaluators = {name: object() for name in DEFAULT_METRICS}

    with tempfile.TemporaryDirectory(prefix="peerliv-foundry-") as temp_dir:
        dataset_path = Path(temp_dir) / "approved-evaluation-data.jsonl"
        write_jsonl(foundry_rows(cases), dataset_path)
        return evaluate_fn(
            data=dataset_path,
            evaluators=evaluators,
            evaluation_name=evaluation_name,
            evaluator_config={
                "groundedness": {"column_mapping": {"query": "${data.query}", "response": "${data.response}", "context": "${data.context}"}},
                "relevance": {"column_mapping": {"query": "${data.query}", "response": "${data.response}", "context": "${data.context}"}},
                "coherence": {"column_mapping": {"query": "${data.query}", "response": "${data.response}"}},
            },
            azure_ai_project=project_endpoint_from_environment(),
            output_path=output_path,
            fail_on_evaluator_errors=True,
            tags={
                "application": "peerliv",
                "environment": environment,
                "data_classification": "curated_synthetic",
                "governance": "phase4_foundry_evaluation",
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run approved PeerLiv retrieval cases as a native Microsoft Foundry evaluation.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=Path("reports/foundry/foundry_evaluation_results.json"))
    parser.add_argument("--name", default="peerliv-retrieval-quality")
    parser.add_argument("--environment", default=os.getenv("APP_ENV", "dev"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    cases = load_approved_cases(args.cases)
    print(f"Validated {len(cases)} approved Foundry evaluation case(s).")
    if args.validate_only:
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_foundry_evaluation(
        cases,
        evaluation_name=f"{args.name}-{args.environment}",
        environment=args.environment,
        output_path=args.output,
    )
    print(f"Foundry evaluation completed; local SDK result written to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
