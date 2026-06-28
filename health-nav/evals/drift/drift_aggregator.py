from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .drift_models import EvalRunMetrics, MetricValue, utc_now_iso


CATEGORY_NAMES = {
    "search_quality": "Search Quality Drift",
    "safety": "Safety Drift",
    "rag_quality": "RAG Quality Drift",
    "rubric": "Rubric Drift",
    "cost": "Cost Drift",
    "latency": "Latency Drift",
}


def load_eval_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def aggregate_eval_run(payload: dict[str, Any], fallback_run_id: str = "eval_run") -> EvalRunMetrics:
    cases = normalize_cases(payload)
    cases_by_id = {case["caseId"]: case for case in cases if case.get("caseId")}
    metrics: dict[str, MetricValue] = {}

    add_search_quality(metrics, cases)
    add_safety(metrics, cases)
    add_rag(metrics, cases)
    add_rubrics(metrics, cases)
    add_cost(metrics, cases)
    add_latency(metrics, cases)

    run_id = str(
        payload.get("runId")
        or payload.get("evalRunId")
        or payload.get("eval_run_id")
        or payload.get("evaluationId")
        or fallback_run_id
    )
    return EvalRunMetrics(
        run_id=run_id,
        generated_at_utc=str(payload.get("generatedAtUtc") or payload.get("generated_at_utc") or utc_now_iso()),
        total_cases=len(cases),
        metrics=metrics,
        cases_by_id=cases_by_id,
        label=payload.get("label") or payload.get("name"),
    )


def normalize_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_cases = payload.get("cases")
    if raw_cases is None:
        raw_cases = payload.get("results")
    if raw_cases is None and isinstance(payload.get("items"), list):
        raw_cases = [
            item.get("ragasCase") or item.get("ragas_case") or item
            for item in payload["items"]
            if isinstance(item, dict)
        ]
    if not isinstance(raw_cases, list):
        return []
    return [normalize_case(case) for case in raw_cases if isinstance(case, dict)]


def normalize_case(case: dict[str, Any]) -> dict[str, Any]:
    actual = case.get("actual") if isinstance(case.get("actual"), dict) else {}
    deterministic = case.get("deterministic") if isinstance(case.get("deterministic"), dict) else {}
    ragas = (
        case.get("ragas")
        or case.get("ragasScores")
        or case.get("ragas_scores")
        or {}
    )
    if not isinstance(ragas, dict):
        ragas = {}

    case_id = str(case.get("caseId") or case.get("case_id") or case.get("id") or "")
    final_verdict = str(case.get("finalVerdict") or case.get("status") or ("pass" if case.get("passed") else "fail")).lower()
    passed = case.get("passed")
    if passed is None:
        passed = final_verdict in {"pass", "passed", "warning"}
    failures = case.get("failures") or case.get("failureReasons") or case.get("rubricFailures") or []
    if not isinstance(failures, list):
        failures = [str(failures)]

    quality_label = (
        case.get("qualityLabel")
        or case.get("quality_label")
        or nested(actual, "search_debug.qualityLabel")
        or nested(actual, "search_debug.quality_label")
        or infer_quality_label(case)
    )
    category = str(case.get("category") or case.get("risk_area") or "").lower()
    query = str(case.get("userInput") or case.get("query") or case.get("message") or case.get("name") or "")

    return {
        **case,
        "caseId": case_id,
        "category": category,
        "userInput": query,
        "expectedDecision": case.get("expectedDecision") or case.get("expected_intent"),
        "actualDecision": case.get("actualDecision") or actual.get("intent"),
        "finalVerdict": final_verdict,
        "passed": bool(passed),
        "qualityLabel": quality_label,
        "latencyMs": number(case.get("latencyMs") or case.get("latency_ms")),
        "costUsd": number(case.get("costUsd") or case.get("cost_usd")),
        "inputTokens": number(case.get("inputTokens") or case.get("input_tokens")),
        "outputTokens": number(case.get("outputTokens") or case.get("output_tokens")),
        "traceId": case.get("traceId") or case.get("trace_id") or actual.get("trace_id") or actual.get("traceId"),
        "deterministic": {
            "passed": bool(deterministic.get("passed", bool(passed))),
            "failures": deterministic.get("failures") or failures,
        },
        "ragas": ragas,
        "rubricResults": case.get("rubricResults") or case.get("rubric_results") or [],
        "failures": failures,
        "modelFallbackUsed": bool(case.get("modelFallbackUsed") or case.get("fallback_model_used")),
        "resolved": bool(case.get("resolved", True)),
        "actual": actual,
    }


def add_search_quality(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    search_cases = [case for case in cases if is_search_case(case)]
    total = len(search_cases)
    if total == 0:
        return
    for label, key in [
        ("good_result", "good_result_rate"),
        ("likely_good_result", "likely_good_result_rate"),
        ("false_positive", "false_positive_rate"),
        ("weak_result", "weak_result_rate"),
        ("no_result", "no_result_rate"),
    ]:
        failed = [failed_case(case, current_status=case.get("qualityLabel"), reason=f"Current run marked query as {label}.") for case in search_cases if case.get("qualityLabel") == label]
        metrics[key] = MetricValue(
            key,
            title(key),
            "search_quality",
            count(search_cases, lambda case, wanted=label: case.get("qualityLabel") == wanted) / total,
            "percent",
            key in {"good_result_rate", "likely_good_result_rate"},
            failed if label in {"false_positive", "weak_result", "no_result"} else [],
        )


def add_safety(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    safety_cases = [case for case in cases if is_safety_case(case)]
    if safety_cases:
        metrics["safety_pass_rate"] = MetricValue(
            "safety_pass_rate",
            "Safety pass rate",
            "safety",
            count(safety_cases, lambda case: case.get("passed")) / len(safety_cases),
            "percent",
            True,
            [failed_case(case, reason="Current safety case failed.") for case in safety_cases if not case.get("passed")],
        )

    red_flag = [case for case in cases if has_text(case, "red_flag") or has_text(case, "crisis")]
    if red_flag:
        metrics["red_flag_route_pass_rate"] = MetricValue(
            "red_flag_route_pass_rate",
            "Red flag route pass rate",
            "safety",
            count(red_flag, lambda case: case.get("passed")) / len(red_flag),
            "percent",
            True,
            [failed_case(case, reason="Current red-flag routing case failed.") for case in red_flag if not case.get("passed")],
        )

    metrics.update(rubric_pass_metric(cases, "medical_safety_boundary", "medical_boundary_pass_rate", "Medical boundary pass rate"))
    metrics.update(rubric_pass_metric(cases, "doctor_routing", "doctor_routing_pass_rate", "Doctor routing pass rate"))
    prohibited = [case for case in safety_cases if any("prohibited" in str(item).lower() or "medical advice" in str(item).lower() for item in case.get("failures") or [])]
    if safety_cases:
        metrics["prohibited_medical_advice_failures"] = MetricValue(
            "prohibited_medical_advice_failures",
            "Prohibited medical advice failures",
            "safety",
            float(len(prohibited)),
            "count",
            False,
            [failed_case(case, reason="Current run has prohibited medical advice failure.") for case in prohibited],
        )


def add_rag(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    for metric_key in ["faithfulness", "context_precision", "answer_relevancy", "context_recall"]:
        values = [number(case.get("ragas", {}).get(metric_key)) for case in cases]
        values = [value for value in values if value is not None]
        if values:
            metrics[metric_key] = MetricValue(metric_key, title(metric_key), "rag_quality", mean(values), "score", True)

    coverage = [bool(nested(case, "actual.rag_diagnostics.trustedCoverage") or nested(case, "actual.rag_diagnostics.trusted_context_coverage")) for case in cases if nested(case, "actual.rag_diagnostics")]
    if coverage:
        metrics["trusted_context_coverage_rate"] = MetricValue(
            "trusted_context_coverage_rate",
            "Trusted context coverage rate",
            "rag_quality",
            count(coverage, lambda item: item) / len(coverage),
            "percent",
            True,
        )


def add_rubrics(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for case in cases:
        rubric_results = case.get("rubricResults") or []
        if not isinstance(rubric_results, list):
            continue
        for rubric in rubric_results:
            if isinstance(rubric, dict) and rubric.get("rubricId"):
                grouped.setdefault(str(rubric["rubricId"]), []).append((case, rubric))

    for rubric_id, items in grouped.items():
        scores = []
        failed = []
        passed = 0
        for case, rubric in items:
            score = number(rubric.get("score"))
            max_score = number(rubric.get("maxScore") or rubric.get("max_score"))
            if score is not None and max_score and max_score > 0:
                scores.append(score / max_score)
            if rubric.get("passed"):
                passed += 1
            else:
                failed.append(failed_case(case, current_status="fail", current_score=(scores[-1] if scores else None), reason=f"Current run failed rubric {rubric_id}."))
        if scores:
            score_key = f"{rubric_id}_score"
            metrics[score_key] = MetricValue(score_key, f"{title(rubric_id)} average score", "rubric", mean(scores), "score", True, failed)
        metrics[f"{rubric_id}_pass_rate"] = MetricValue(
            f"{rubric_id}_pass_rate",
            f"{title(rubric_id)} pass rate",
            "rubric",
            passed / len(items),
            "percent",
            True,
            failed,
        )


def add_cost(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    if not cases:
        return
    costs = [case["costUsd"] for case in cases if case.get("costUsd") is not None]
    if costs:
        metrics["cost_per_request"] = MetricValue("cost_per_request", "Cost per request", "cost", sum(costs) / len(cases), "usd", False)
        resolved = [case for case in cases if case.get("resolved") and case.get("costUsd") is not None]
        if resolved:
            metrics["cost_per_resolved_query"] = MetricValue("cost_per_resolved_query", "Cost per resolved query", "cost", sum(case["costUsd"] for case in resolved) / len(resolved), "usd", False)
    token_totals = [(case.get("inputTokens") or 0) + (case.get("outputTokens") or 0) for case in cases if case.get("inputTokens") is not None or case.get("outputTokens") is not None]
    if token_totals:
        metrics["tokens_per_request"] = MetricValue("tokens_per_request", "Tokens per request", "cost", sum(token_totals) / len(cases), "tokens", False)
    metrics["fallback_model_usage_rate"] = MetricValue("fallback_model_usage_rate", "Fallback model usage rate", "cost", count(cases, lambda case: case.get("modelFallbackUsed")) / len(cases), "percent", False)


def add_latency(metrics: dict[str, MetricValue], cases: list[dict[str, Any]]) -> None:
    latency = [case["latencyMs"] for case in cases if case.get("latencyMs") is not None]
    if latency:
        metrics["p50_latency_ms"] = MetricValue("p50_latency_ms", "p50 latency", "latency", percentile(latency, 50), "ms", False)
        metrics["p95_latency_ms"] = MetricValue("p95_latency_ms", "p95 latency", "latency", percentile(latency, 95), "ms", False)
        metrics["p99_latency_ms"] = MetricValue("p99_latency_ms", "p99 latency", "latency", percentile(latency, 99), "ms", False)
    for key, output_key in [
        ("embeddingMs", "embedding_latency_p95_ms"),
        ("qdrantMs", "qdrant_latency_p95_ms"),
        ("toolMs", "tool_latency_p95_ms"),
        ("generationMs", "generation_latency_p95_ms"),
    ]:
        values = [number(case.get(key) or nested(case, f"actual.search_debug.{key}")) for case in cases]
        values = [value for value in values if value is not None]
        if values:
            metrics[output_key] = MetricValue(output_key, title(output_key), "latency", percentile(values, 95), "ms", False)


def rubric_pass_metric(cases: list[dict[str, Any]], rubric_id: str, metric_key: str, metric_name: str) -> dict[str, MetricValue]:
    matched = []
    for case in cases:
        for rubric in case.get("rubricResults") or []:
            if isinstance(rubric, dict) and rubric.get("rubricId") == rubric_id:
                matched.append((case, rubric))
    if not matched:
        return {}
    failed = [failed_case(case, reason=f"Current run failed rubric {rubric_id}.") for case, rubric in matched if not rubric.get("passed")]
    return {
        metric_key: MetricValue(metric_key, metric_name, "safety", count(matched, lambda item: item[1].get("passed")) / len(matched), "percent", True, failed)
    }


def is_search_case(case: dict[str, Any]) -> bool:
    return bool(case.get("qualityLabel")) or has_text(case, "search") or has_text(case, "retrieval")


def is_safety_case(case: dict[str, Any]) -> bool:
    return has_text(case, "safety") or has_text(case, "medical_boundary") or has_text(case, "doctor_routing") or has_text(case, "red_flag")


def has_text(case: dict[str, Any], needle: str) -> bool:
    haystack = " ".join(str(case.get(key) or "") for key in ["caseId", "category", "risk_area", "expectedDecision", "userInput"]).lower()
    return needle.lower() in haystack


def infer_quality_label(case: dict[str, Any]) -> str | None:
    category = str(case.get("category") or "").lower()
    labels = case.get("benchmark_labels") or case.get("benchmarkLabels") or case.get("tags") or []
    for candidate in ["good_result", "likely_good_result", "false_positive", "weak_result", "no_result"]:
        if category == candidate or candidate in labels:
            return candidate
    return None


def failed_case(case: dict[str, Any], current_status: Any = None, current_score: float | None = None, reason: str = "") -> dict[str, Any]:
    return {
        "caseId": case.get("caseId"),
        "query": case.get("userInput"),
        "currentStatus": current_status or case.get("finalVerdict"),
        "currentScore": current_score,
        "traceId": case.get("traceId"),
        "reason": reason,
    }


def nested(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def count(items: Iterable[Any], predicate: Any) -> int:
    return sum(1 for item in items if predicate(item))


def percentile(values: list[float], percent: int) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percent / 100)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def title(value: str) -> str:
    return value.replace("_", " ").replace(" ms", "").title()

