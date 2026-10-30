from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .drift_aggregator import CATEGORY_NAMES
from .drift_models import EvalRunMetrics, MetricValue, utc_now_iso


DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parent / "drift_thresholds.json"
STATUS_ORDER = {"ok": 0, "unknown": 1, "warning": 2, "critical": 3}


def load_thresholds(path: Path = DEFAULT_THRESHOLDS_PATH) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Drift thresholds must be a JSON object.")
    return payload


def generate_drift_report(
    baseline: EvalRunMetrics,
    current: EvalRunMetrics,
    thresholds: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    threshold_config = thresholds or load_thresholds()
    metric_keys = sorted(set(baseline.metrics) | set(current.metrics))
    categories: dict[str, list[dict[str, Any]]] = {}

    for metric_key in metric_keys:
        baseline_metric = baseline.metrics.get(metric_key)
        current_metric = current.metrics.get(metric_key)
        metric = compare_metric(metric_key, baseline_metric, current_metric, threshold_config.get(metric_key, {}), baseline, current)
        categories.setdefault(metric["categoryKey"], []).append(metric)

    category_items = []
    for category_key, metrics in categories.items():
        status = worst_status(metric["status"] for metric in metrics)
        category_items.append(
            {
                "categoryKey": category_key,
                "categoryName": CATEGORY_NAMES.get(category_key, category_key.replace("_", " ").title()),
                "status": status,
                "metrics": metrics,
            }
        )

    summary = summarize(category_items)
    overall_status = "critical" if summary["critical"] else "warning" if summary["warning"] else "unknown" if summary["unknown"] else "ok"
    return {
        "driftRunId": f"drift_{uuid.uuid4().hex[:12]}",
        "baselineRunId": baseline.run_id,
        "currentRunId": current.run_id,
        "baselineLabel": baseline.label or baseline.run_id,
        "currentLabel": current.label or current.run_id,
        "generatedAtUtc": utc_now_iso(),
        "overallStatus": overall_status,
        "summary": summary,
        "categories": sorted(category_items, key=lambda item: item["categoryKey"]),
        "metadata": {
            "baselineGeneratedAtUtc": baseline.generated_at_utc,
            "currentGeneratedAtUtc": current.generated_at_utc,
            "baselineTotalCases": baseline.total_cases,
            "currentTotalCases": current.total_cases,
            "purpose": "AI governance and incident investigation; not runtime decision-making.",
        },
    }


def compare_metric(
    metric_key: str,
    baseline: MetricValue | None,
    current: MetricValue | None,
    thresholds: dict[str, Any],
    baseline_run: EvalRunMetrics,
    current_run: EvalRunMetrics,
) -> dict[str, Any]:
    template = current or baseline
    baseline_value = baseline.value if baseline else None
    current_value = current.value if current else None
    absolute = current_value - baseline_value if current_value is not None and baseline_value is not None else None
    relative = None
    if absolute is not None and baseline_value not in (None, 0):
        relative = (absolute / baseline_value) * 100

    higher_is_better = bool(thresholds.get("higherIsBetter", template.higher_is_better if template else True))
    status, reason = classify_status(absolute, relative, thresholds, higher_is_better, baseline_value, current_value)
    failed_cases = attach_baseline_cases(current.failed_cases if current else [], baseline_run)

    return {
        "metricKey": metric_key,
        "metricName": template.metric_name if template else metric_key,
        "categoryKey": template.category_key if template else "unknown",
        "baselineValue": baseline_value,
        "currentValue": current_value,
        "absoluteDrift": absolute,
        "relativeDriftPercent": relative,
        "direction": direction(absolute),
        "unit": template.unit if template else "count",
        "higherIsBetter": higher_is_better,
        "thresholdWarning": thresholds.get("warningAbsolute") or thresholds.get("warningRelativePercent"),
        "thresholdCritical": thresholds.get("criticalAbsolute") or thresholds.get("criticalRelativePercent"),
        "status": status,
        "reason": reason,
        "failedCases": failed_cases,
    }


def classify_status(
    absolute: float | None,
    relative: float | None,
    thresholds: dict[str, Any],
    higher_is_better: bool,
    baseline_value: float | None,
    current_value: float | None,
) -> tuple[str, str]:
    if baseline_value is None or current_value is None:
        return "unknown", "Baseline or current value is missing."

    bad_absolute = absolute if not higher_is_better else -absolute if absolute is not None else None
    bad_relative = relative if not higher_is_better else -relative if relative is not None else None

    critical_abs = thresholds.get("criticalAbsolute")
    warning_abs = thresholds.get("warningAbsolute")
    if higher_is_better:
        critical_abs = -critical_abs if isinstance(critical_abs, (int, float)) and critical_abs < 0 else critical_abs
        warning_abs = -warning_abs if isinstance(warning_abs, (int, float)) and warning_abs < 0 else warning_abs

    if bad_absolute is not None and critical_abs is not None and bad_absolute >= float(critical_abs):
        return "critical", "Absolute drift crossed the critical threshold."
    if bad_relative is not None and thresholds.get("criticalRelativePercent") is not None and bad_relative >= float(thresholds["criticalRelativePercent"]):
        return "critical", "Relative drift crossed the critical threshold."
    if bad_absolute is not None and warning_abs is not None and bad_absolute >= float(warning_abs):
        return "warning", "Absolute drift crossed the warning threshold."
    if bad_relative is not None and thresholds.get("warningRelativePercent") is not None and bad_relative >= float(thresholds["warningRelativePercent"]):
        return "warning", "Relative drift crossed the warning threshold."
    return "ok", "Drift is within configured thresholds."


def attach_baseline_cases(failed_cases: list[dict[str, Any]], baseline: EvalRunMetrics) -> list[dict[str, Any]]:
    enriched = []
    for item in failed_cases:
        case_id = item.get("caseId")
        baseline_case = baseline.cases_by_id.get(case_id or "")
        enriched.append(
            {
                **item,
                "baselineStatus": baseline_case.get("qualityLabel") or baseline_case.get("finalVerdict") if baseline_case else item.get("baselineStatus"),
                "baselineScore": case_score(baseline_case) if baseline_case else item.get("baselineScore"),
            }
        )
    return enriched


def case_score(case: dict[str, Any] | None) -> float | None:
    if not case:
        return None
    if case.get("qualityLabel") in {"good_result", "likely_good_result"} or case.get("passed"):
        return 1.0
    if case.get("qualityLabel") in {"false_positive", "weak_result", "no_result"} or not case.get("passed"):
        return 0.0
    return None


def summarize(categories: list[dict[str, Any]]) -> dict[str, int]:
    metrics = [metric for category in categories for metric in category["metrics"]]
    return {
        "totalMetrics": len(metrics),
        "ok": sum(1 for metric in metrics if metric["status"] == "ok"),
        "warning": sum(1 for metric in metrics if metric["status"] == "warning"),
        "critical": sum(1 for metric in metrics if metric["status"] == "critical"),
        "unknown": sum(1 for metric in metrics if metric["status"] == "unknown"),
    }


def worst_status(statuses: Any) -> str:
    return max(statuses, key=lambda item: STATUS_ORDER.get(item, 0), default="unknown")


def direction(absolute: float | None) -> str:
    if absolute is None or abs(absolute) < 0.0000001:
        return "unchanged"
    return "increase" if absolute > 0 else "decrease"

