from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class MetricValue:
    metric_key: str
    metric_name: str
    category_key: str
    value: float | None
    unit: str
    higher_is_better: bool
    failed_cases: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvalRunMetrics:
    run_id: str
    generated_at_utc: str
    total_cases: int
    metrics: dict[str, MetricValue]
    cases_by_id: dict[str, dict[str, Any]]
    label: str | None = None


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

