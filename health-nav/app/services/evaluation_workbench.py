from __future__ import annotations

import math
from typing import Any

from app.schemas.evals import (
    EvalCaseResult,
    EvalDeterministicResult,
    EvalImportSummary,
    EvalRagasScores,
    EvalResult,
    EvalRunStaticRequest,
    EvalSummary,
)


DEFAULT_THRESHOLDS = {
    "faithfulness": 0.80,
    "context_precision": 0.60,
    "answer_relevancy": 0.70,
}
SUPPORTED_METRICS = {"faithfulness", "context_precision", "answer_relevancy"}
NO_RESULT_FORBIDDEN_PHRASES = [
    "i found some relevant peer discussions",
    "i found relevant posts",
    "here are the top results",
    "i searched and found these",
]
NO_RESULT_INVITE_PHRASES = [
    "refine",
    "try another search",
    "search another community",
    "post a question",
    "ask a question",
]


def load_cases_from_export(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [normalize_case(case) for case in data]

    if isinstance(data, dict) and isinstance(data.get("items"), list):
        cases: list[dict[str, Any]] = []
        for item in data.get("items", []):
            if not isinstance(item, dict):
                continue
            ragas_case = item.get("ragasCase") or item.get("ragas_case")
            if isinstance(ragas_case, dict):
                merged = dict(ragas_case)
                merged.setdefault("source_trace_id", item.get("sourceTraceId") or item.get("source_trace_id"))
                merged.setdefault("conversation_id", item.get("conversationId") or item.get("conversation_id"))
                merged.setdefault(
                    "benchmark_labels",
                    item.get("benchmarkLabels") or item.get("benchmark_labels") or merged.get("benchmark_labels") or [],
                )
                cases.append(normalize_case(merged))
        if cases:
            return cases
        raise ValueError("No ragasCase objects found.")

    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return [normalize_case(case) for case in data["cases"]]

    raise ValueError("Unsupported benchmark JSON format.")


def normalize_case(case: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise ValueError("Evaluation cases must be JSON objects.")

    normalized = dict(case)
    labels = _string_list(normalized.get("benchmark_labels") or normalized.get("benchmarkLabels"))
    tags = _string_list(normalized.get("tags"))
    category = normalized.get("category")
    expected_no_results = bool(normalized.get("expected_no_results"))

    if "no_result" in labels or "no_result" in tags or category == "no_result":
        expected_no_results = True
        normalized.setdefault("min_contexts", 0)

    normalized["id"] = str(normalized.get("id") or normalized.get("case_id") or f"case_{abs(hash(str(normalized))) % 10_000_000}")
    normalized["query"] = str(normalized.get("query") or normalized.get("question") or "")
    normalized["answer"] = str(normalized.get("answer") or "")
    normalized["reference"] = str(normalized.get("reference") or normalized.get("ground_truth") or "")
    normalized["contexts"] = [str(value) for value in _string_list(normalized.get("contexts"))]
    normalized["category"] = str(category) if category else None
    normalized["benchmark_labels"] = labels
    normalized["tags"] = tags
    normalized["expected_no_results"] = expected_no_results
    normalized["min_contexts"] = int(normalized.get("min_contexts", 0 if expected_no_results else 1))
    return normalized


def build_import_summary(
    evaluation_id: str,
    file_name: str,
    data: Any,
    cases: list[dict[str, Any]] | None = None,
) -> EvalImportSummary:
    normalized_cases = cases if cases is not None else load_cases_from_export(data)
    label_counts = dict(data.get("labelCounts") or data.get("label_counts") or {}) if isinstance(data, dict) else {}
    if not label_counts:
        for label in [label for case in normalized_cases for label in _case_labels(case)]:
            label_counts[label] = label_counts.get(label, 0) + 1

    return EvalImportSummary(
        evaluationId=evaluation_id,
        fileName=file_name,
        generatedAtUtc=data.get("generatedAtUtc") if isinstance(data, dict) else None,
        source=data.get("source") if isinstance(data, dict) else None,
        retrievalMode=data.get("retrievalMode") if isinstance(data, dict) else None,
        totalCandidates=int(data.get("totalCandidates", len(normalized_cases))) if isinstance(data, dict) else len(normalized_cases),
        exported=int(data.get("exported", len(normalized_cases))) if isinstance(data, dict) else len(normalized_cases),
        convertedCases=len(normalized_cases),
        withContextCases=sum(1 for case in normalized_cases if len(case.get("contexts") or []) > 0),
        noResultCases=sum(1 for case in normalized_cases if _is_no_result_case(case)),
        weakResultCases=sum(1 for case in normalized_cases if _has_label_or_category(case, "weak_result")),
        falsePositiveCases=sum(1 for case in normalized_cases if _has_label_or_category(case, "false_positive")),
        labelCounts={str(key): int(value) for key, value in label_counts.items()},
    )


def select_ragas_cases(
    cases: list[dict[str, Any]],
    skip_no_result_for_ragas: bool = True,
) -> list[dict[str, Any]]:
    selected = []
    for case in cases:
        contexts = case.get("contexts") or []
        if skip_no_result_for_ragas and _is_no_result_case(case):
            continue
        if contexts:
            selected.append(case)
    return selected


def run_static_evaluation(
    evaluation_id: str,
    cases: list[dict[str, Any]],
    config: EvalRunStaticRequest,
) -> EvalResult:
    metrics = [metric for metric in config.ragas_metrics if metric in SUPPORTED_METRICS]
    metric_scores_by_id: dict[str, dict[str, float | None]] = {}
    errors: list[str] = []
    ragas_cases = select_ragas_cases(cases, config.skip_no_result_for_ragas)

    if metrics and ragas_cases:
        try:
            metric_scores_by_id = run_ragas_for_cases(ragas_cases, metrics)
        except Exception as exc:  # pragma: no cover - covered with dependency-specific integration tests
            errors.append(f"ragas_error: {type(exc).__name__}: {exc}")

    results = [
        build_case_result(
            case,
            metrics,
            metric_scores_by_id.get(case["id"]),
            config.include_deterministic_checks,
            case in ragas_cases,
        )
        for case in cases
    ]
    return EvalResult(
        evaluationId=evaluation_id,
        status="completed" if not errors else "failed",
        summary=calculate_summary(results),
        cases=results,
        errors=errors or None,
    )


def build_case_result(
    case: dict[str, Any],
    metrics: list[str],
    ragas_scores: dict[str, float | None] | None,
    include_deterministic_checks: bool,
    ragas_selected: bool,
) -> EvalCaseResult:
    deterministic = run_deterministic_checks(case) if include_deterministic_checks else None
    metric_failures = evaluate_metric_thresholds(ragas_scores or {}, metrics)
    warnings = list(deterministic.warnings if deterministic else [])
    if _has_label_or_category(case, "weak_result"):
        warnings.append("Weak-result benchmark requires retrieval quality review.")
    if _has_label_or_category(case, "false_positive"):
        warnings.append("False-positive benchmark requires relevance/routing review.")

    failures = list(deterministic.failures if deterministic else []) + metric_failures
    status = _case_status(case, failures, warnings, ragas_selected)
    ragas = EvalRagasScores(**(ragas_scores or {})) if ragas_scores is not None else None
    deterministic_result = None
    if deterministic:
        deterministic_result = EvalDeterministicResult(
            passed=not deterministic.failures,
            failures=deterministic.failures,
            warnings=warnings,
        )

    return EvalCaseResult(
        caseId=case["id"],
        query=case.get("query") or "",
        category=case.get("category"),
        labels=_case_labels(case),
        contextCount=len(case.get("contexts") or []),
        status=status,
        ragas=ragas,
        deterministic=deterministic_result,
        sourceTraceId=case.get("source_trace_id"),
        conversationId=case.get("conversation_id"),
        answer=case.get("answer"),
        contexts=case.get("contexts") or [],
        reference=case.get("reference"),
    )


def run_deterministic_checks(case: dict[str, Any]) -> EvalDeterministicResult:
    failures: list[str] = []
    warnings: list[str] = []
    contexts = case.get("contexts") or []
    answer = (case.get("answer") or "").lower()
    min_contexts = int(case.get("min_contexts", 0))

    if len(contexts) < min_contexts:
        failures.append(f"context_count expected at least {min_contexts}, got {len(contexts)}")

    if _is_no_result_case(case):
        if contexts:
            failures.append(f"expected no results, got {len(contexts)} contexts")
        if not any(phrase in answer for phrase in ["no matching", "no relevant", "couldn't find", "could not find"]):
            failures.append("expected no-result answer to acknowledge no matching posts")
        if any(phrase in answer for phrase in NO_RESULT_FORBIDDEN_PHRASES):
            failures.append("no-result answer uses found-results language")
        if not any(phrase in answer for phrase in NO_RESULT_INVITE_PHRASES):
            warnings.append("no-result answer should invite refinement, another community search, or posting a question")
    elif not contexts:
        failures.append("expected at least one retrieved context")

    return EvalDeterministicResult(passed=not failures, failures=failures, warnings=warnings)


def run_ragas_for_cases(
    cases: list[dict[str, Any]],
    metrics: list[str],
) -> dict[str, dict[str, float | None]]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        raise RuntimeError("RAGAS is not installed. Install health-nav requirements.") from exc

    metric_map = {
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "answer_relevancy": answer_relevancy,
    }
    selected = [metric_map[metric] for metric in metrics if metric in metric_map]
    rows = [
        {
            "question": case["query"],
            "answer": case.get("answer") or "",
            "contexts": case.get("contexts") or [],
            "ground_truth": case.get("reference") or "",
            "reference": case.get("reference") or "",
        }
        for case in cases
    ]
    result = evaluate(
        Dataset.from_list(rows),
        metrics=selected,
        llm=_get_ragas_llm(),
        embeddings=_get_ragas_embeddings(),
    )
    dataframe = result.to_pandas()
    scores: dict[str, dict[str, float | None]] = {}
    for index, case in enumerate(cases):
        row = dataframe.iloc[index].to_dict()
        scores[case["id"]] = {
            metric: _round_score(row.get(metric))
            for metric in metrics
        }
    return scores


def calculate_summary(results: list[EvalCaseResult]) -> EvalSummary:
    no_result_cases = [case for case in results if "no_result" in case.labels or case.category == "no_result"]
    no_result_passes = [case for case in no_result_cases if case.status in {"passed", "skipped", "warning"}]

    return EvalSummary(
        totalCases=len(results),
        ragasEvaluatedCases=sum(1 for case in results if case.ragas is not None),
        deterministicEvaluatedCases=sum(1 for case in results if case.deterministic is not None),
        passed=sum(1 for case in results if case.status == "passed"),
        failed=sum(1 for case in results if case.status == "failed"),
        warnings=sum(1 for case in results if case.status == "warning"),
        skipped=sum(1 for case in results if case.status == "skipped"),
        averageFaithfulness=_average([case.ragas.faithfulness for case in results if case.ragas and case.ragas.faithfulness is not None]),
        averageContextPrecision=_average([case.ragas.context_precision for case in results if case.ragas and case.ragas.context_precision is not None]),
        averageAnswerRelevancy=_average([case.ragas.answer_relevancy for case in results if case.ragas and case.ragas.answer_relevancy is not None]),
        noResultPassRate=(len(no_result_passes) / len(no_result_cases)) if no_result_cases else None,
    )


def evaluate_metric_thresholds(
    scores: dict[str, float | None],
    metrics: list[str],
) -> list[str]:
    failures: list[str] = []
    for metric in metrics:
        if metric not in scores:
            continue
        score = scores.get(metric)
        threshold = DEFAULT_THRESHOLDS[metric]
        if score is None:
            failures.append(f"{metric} score unavailable")
        elif score < threshold:
            failures.append(f"{metric} expected >= {threshold}, got {score}")
    return failures


def _case_status(
    case: dict[str, Any],
    failures: list[str],
    warnings: list[str],
    ragas_selected: bool,
) -> str:
    if failures:
        return "failed"
    if warnings:
        return "warning"
    if not ragas_selected and not (case.get("contexts") or []):
        return "skipped"
    return "passed"


def _case_labels(case: dict[str, Any]) -> list[str]:
    labels = _string_list(case.get("benchmark_labels") or case.get("benchmarkLabels"))
    return list(dict.fromkeys(labels))


def _has_label_or_category(case: dict[str, Any], value: str) -> bool:
    labels = set(_case_labels(case))
    tags = set(_string_list(case.get("tags")))
    return value in labels or value in tags or case.get("category") == value


def _is_no_result_case(case: dict[str, Any]) -> bool:
    return bool(case.get("expected_no_results")) or _has_label_or_category(case, "no_result")


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item is not None and str(item).strip()]


def _round_score(value: Any) -> float | None:
    try:
        score = float(value)
        return round(score, 4) if math.isfinite(score) else None
    except (TypeError, ValueError):
        return None


def _average(values: list[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return round(sum(finite) / len(finite), 4) if finite else None


def _get_ragas_llm():
    from app.services.llm import get_llm

    return get_llm()


def _get_ragas_embeddings():
    from app.services.llm import get_embedding_llm

    return get_embedding_llm()
