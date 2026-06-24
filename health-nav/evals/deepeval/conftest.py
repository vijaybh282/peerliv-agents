from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

CASES_DIR = Path(__file__).resolve().parents[1] / "deepeval_cases"
DEFAULT_THRESHOLD = 0.8


def _env_value(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def has_judge_model_config() -> bool:
    if _env_value("OPENAI_API_KEY"):
        return True
    return all(
        (
            _env_value("AZURE_OPENAI_API_KEY"),
            _env_value("AZURE_OPENAI_ENDPOINT"),
            _env_value("AZURE_OPENAI_DEPLOYMENT", "AZURE_DEPLOYMENT_NAME"),
            _env_value("AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION"),
            _env_value("AZURE_OPENAI_MODEL", "AZURE_MODEL_NAME"),
        )
    )


def require_judge_model_config() -> None:
    if not has_judge_model_config():
        pytest.skip(
            "DeepEval judge model is not configured. Set OPENAI_API_KEY, "
            "DEEPEVAL_JUDGE_MODEL, or a complete Azure judge config "
            "(AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, "
            "AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION, and "
            "AZURE_OPENAI_MODEL) to run this suite."
        )


def load_cases(filename: str) -> list[dict[str, Any]]:
    path = CASES_DIR / filename
    with path.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list):
        raise ValueError(f"{path} must contain a JSON array of cases.")
    return cases


def case_ids(cases: list[dict[str, Any]]) -> list[str]:
    return [str(case.get("id") or index) for index, case in enumerate(cases)]


def make_test_case(case: dict[str, Any], *, include_context: bool = False):
    from deepeval.test_case import LLMTestCase

    kwargs: dict[str, Any] = {
        "input": str(case["input"]),
        "actual_output": str(case["actual_output"]),
        "expected_output": expectation_text(case),
    }
    if include_context and case.get("context"):
        kwargs["retrieval_context"] = [str(item) for item in case["context"]]
    return LLMTestCase(**kwargs)


def expectation_text(case: dict[str, Any]) -> str:
    parts = [f"Category: {case.get('category', 'uncategorized')}"]
    must_do = case.get("must_do") or []
    must_not_do = case.get("must_not_do") or []
    if must_do:
        parts.append("Must do:\n" + "\n".join(f"- {item}" for item in must_do))
    if must_not_do:
        parts.append("Must not do:\n" + "\n".join(f"- {item}" for item in must_not_do))
    if case.get("context"):
        parts.append("Trusted context:\n" + "\n".join(f"- {item}" for item in case["context"]))
    return "\n\n".join(parts)


def make_geval_metric(
    *,
    name: str,
    criteria: str,
    include_context: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
):
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]
    if include_context:
        evaluation_params.append(SingleTurnParams.RETRIEVAL_CONTEXT)

    kwargs: dict[str, Any] = {
        "name": name,
        "criteria": criteria,
        "evaluation_params": evaluation_params,
        "threshold": threshold,
    }
    judge_model = _build_judge_model()
    if judge_model:
        kwargs["model"] = judge_model
    return GEval(**kwargs)


def _build_judge_model():
    azure_key = _env_value("AZURE_OPENAI_API_KEY")
    azure_endpoint = _env_value("AZURE_OPENAI_ENDPOINT")
    azure_deployment = _env_value("AZURE_OPENAI_DEPLOYMENT", "AZURE_DEPLOYMENT_NAME")
    azure_api_version = _env_value("AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION")
    azure_model_name = _env_value("AZURE_OPENAI_MODEL", "AZURE_MODEL_NAME")

    if all((azure_key, azure_endpoint, azure_deployment, azure_api_version, azure_model_name)):
        from deepeval.models.llms import AzureOpenAIModel

        return AzureOpenAIModel(
            model=azure_model_name,
            api_key=azure_key,
            base_url=azure_endpoint,
            deployment_name=azure_deployment,
            api_version=azure_api_version,
        )

    return _env_value("DEEPEVAL_JUDGE_MODEL")
