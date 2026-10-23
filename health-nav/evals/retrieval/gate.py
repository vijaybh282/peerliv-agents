"""Pass/fail check of a retrieval benchmark report against agreed minimums.

A benchmark run prints numbers; this turns them into a decision, so a ranking regression fails a
build instead of waiting for someone to read a table. Thresholds live in ``thresholds.json`` and are
set a little below what the current system scores, so normal noise passes and a real drop fails.
When a change is meant to move the numbers, update the thresholds in the same pull request.
"""

from __future__ import annotations

from typing import Any, Mapping


def evaluate(report: Mapping[str, Any], thresholds: Mapping[str, Any]) -> list[str]:
    """Return a message for every threshold the report breaks. Empty means the gate passes."""
    summary = report.get("summary", {})
    failures: list[str] = []

    failures += _check_metrics("overall", summary, thresholds.get("overall", {}))

    by_kind = summary.get("byKind", {})
    for kind, rules in thresholds.get("byKind", {}).items():
        entry = by_kind.get(kind)
        if entry is None:
            failures.append(f"{kind}: no cases of this kind ran (was the golden set changed?)")
            continue
        failures += _check_metrics(kind, entry, rules)

    allowed_missing = int(thresholds.get("maxMissingLabelled", 0))
    missing = report.get("missingLabelled", [])
    if len(missing) > allowed_missing:
        failures.append(
            f"{len(missing)} labelled post(s) are not in the index (allowed {allowed_missing}); the index "
            f"or the golden set has drifted, e.g. {missing[0]}"
        )
    return failures


def _check_metrics(scope: str, values: Mapping[str, Any], rules: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    for metric, bounds in rules.items():
        if metric not in values:
            failures.append(f"{scope}: metric {metric} is missing from the report")
            continue
        actual = float(values[metric])
        if "min" in bounds and actual < float(bounds["min"]):
            failures.append(f"{scope}: {metric} {actual:.3f} is below the minimum {float(bounds['min']):.3f}")
        if "max" in bounds and actual > float(bounds["max"]):
            failures.append(f"{scope}: {metric} {actual:.3f} is above the maximum {float(bounds['max']):.3f}")
    return failures


def render(report: Mapping[str, Any], failures: list[str]) -> str:
    """A short markdown summary, suitable for a CI job summary."""
    summary = report.get("summary", {})
    lines = [
        f"### Retrieval benchmark: {'FAILED' if failures else 'passed'}",
        "",
        f"`{report.get('label')}` on `{report.get('config', {}).get('collection')}`, "
        f"{summary.get('cases')} cases ({report.get('labelStatus', 'labels unreviewed')[:60]}).",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for key, label in (
        ("hitRate", "hit rate"), ("mrr", "MRR"), ("ndcg", "nDCG@5"),
        ("duplicateRate", "duplicate rate"), ("correctAbstentionRate", "correct abstention"),
    ):
        if key in summary:
            lines.append(f"| {label} | {float(summary[key]):.3f} |")
    if failures:
        lines += ["", "**Failures**", ""] + [f"- {message}" for message in failures]
    return "\n".join(lines)
