"""Privacy-safe evaluation and drift telemetry for Azure Monitor.

Only aggregate counts, bounded metric names, statuses, and scores are emitted.
Case text, prompts, answers, context, identifiers, and failure messages are
deliberately excluded.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from .observability import peerliv_span


_BOUNDED_NAME = re.compile(r"[^a-z0-9_.-]+")
_ALLOWED_RESULTS = frozenset({"passed", "failed", "warning", "skipped", "unknown"})
_ALLOWED_DRIFT = frozenset({"ok", "warning", "critical", "unknown"})


def _value(source: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(source, Mapping) and name in source:
            return source[name]
        if hasattr(source, name):
            return getattr(source, name)
    return default


def _bounded_name(value: Any, fallback: str) -> str:
    normalized = _BOUNDED_NAME.sub("_", str(value or "").strip().lower()).strip("_.-")
    return (normalized or fallback)[:64]


def evaluation_summary_attributes(result: Any, suite: str = "static_workbench") -> dict[str, Any]:
    summary = _value(result, "summary", default={}) or {}
    status = str(_value(result, "status", default="unknown")).lower()
    passed = int(_value(summary, "passed", default=_value(result, "passed", default=0)) or 0)
    failed = int(_value(summary, "failed", default=_value(result, "failed", default=0)) or 0)
    warnings = int(_value(summary, "warnings", default=_value(result, "warnings", default=0)) or 0)
    cases = _value(result, "cases", "results", default=[]) or []
    total = int(_value(summary, "total_cases", "totalCases", default=len(cases)) or 0)
    if status == "unknown" and (passed or failed or warnings or total):
        status = "failed" if failed else "warning" if warnings else "passed"
    normalized_status = "passed" if status == "completed" else status if status in _ALLOWED_RESULTS else "unknown"
    return {
        "peerliv.evaluation.suite": _bounded_name(suite, "evaluation"),
        "peerliv.evaluation.run_kind": "evaluation",
        "peerliv.evaluation.result": normalized_status,
        "peerliv.evaluation.total_cases": total,
        "peerliv.evaluation.passed": passed,
        "peerliv.evaluation.failed": failed,
        "peerliv.evaluation.warnings": warnings,
    }


def record_evaluation_summary(result: Any, suite: str = "static_workbench") -> None:
    attributes = evaluation_summary_attributes(result, suite)
    with peerliv_span("peerliv.evaluation.run", attributes):
        summary = _value(result, "summary", default={}) or {}
        for source_name, metric_name in (
            (("average_faithfulness", "averageFaithfulness"), "faithfulness"),
            (("average_context_precision", "averageContextPrecision"), "context_precision"),
            (("average_answer_relevancy", "averageAnswerRelevancy"), "answer_relevancy"),
            (("no_result_pass_rate", "noResultPassRate"), "no_result_pass_rate"),
        ):
            score = _value(summary, *source_name)
            if isinstance(score, (int, float)):
                with peerliv_span(
                    "peerliv.evaluation.metric",
                    {
                        "peerliv.evaluation.suite": attributes["peerliv.evaluation.suite"],
                        "peerliv.evaluation.metric": metric_name,
                        "peerliv.evaluation.score": float(score),
                        "peerliv.evaluation.result": attributes["peerliv.evaluation.result"],
                    },
                ):
                    pass


def record_evaluation_failure(suite: str = "static_workbench") -> None:
    with peerliv_span(
        "peerliv.evaluation.run",
        {
            "peerliv.evaluation.suite": _bounded_name(suite, "evaluation"),
            "peerliv.evaluation.run_kind": "evaluation",
            "peerliv.evaluation.result": "failed",
        },
    ):
        pass


def drift_summary_attributes(report: Mapping[str, Any]) -> dict[str, Any]:
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}
    status = str(report.get("overallStatus") or "unknown").lower()
    return {
        "peerliv.evaluation.suite": "drift",
        "peerliv.evaluation.run_kind": "drift",
        "peerliv.evaluation.result": "failed" if status == "critical" else "warning" if status == "warning" else "passed" if status == "ok" else "unknown",
        "peerliv.evaluation.drift_status": status if status in _ALLOWED_DRIFT else "unknown",
        "peerliv.evaluation.total_cases": int(summary.get("totalMetrics") or 0),
        "peerliv.evaluation.failed": int(summary.get("critical") or 0),
        "peerliv.evaluation.warnings": int(summary.get("warning") or 0),
    }


def record_drift_summary(report: Mapping[str, Any]) -> None:
    attributes = drift_summary_attributes(report)
    with peerliv_span("peerliv.evaluation.drift", attributes):
        for category in report.get("categories") or []:
            if not isinstance(category, Mapping):
                continue
            for metric in category.get("metrics") or []:
                if not isinstance(metric, Mapping):
                    continue
                score = metric.get("currentValue")
                status = str(metric.get("status") or "unknown").lower()
                metric_attributes = {
                    "peerliv.evaluation.suite": "drift",
                    "peerliv.evaluation.metric": _bounded_name(metric.get("metricKey"), "metric"),
                    "peerliv.evaluation.result": "failed" if status == "critical" else "warning" if status == "warning" else "passed" if status == "ok" else "unknown",
                    "peerliv.evaluation.drift_status": status if status in _ALLOWED_DRIFT else "unknown",
                }
                if isinstance(score, (int, float)):
                    metric_attributes["peerliv.evaluation.score"] = float(score)
                with peerliv_span("peerliv.evaluation.drift.metric", metric_attributes):
                    pass
