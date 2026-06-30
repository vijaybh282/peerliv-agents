from __future__ import annotations

import re
import sys
from pathlib import Path


ALLOWED_LABELS = {
    "agent",
    "model",
    "status",
    "decision",
    "route",
    "type",
    "tool",
    "mode",
    "cache_type",
    "result",
    "method",
}

SUSPICIOUS = {
    "user",
    "user_id",
    "post",
    "post_id",
    "conversation",
    "conversation_id",
    "trace",
    "trace_id",
    "query",
    "message",
    "error",
    "error_message",
    "errormessage",
    "title",
    "community",
}

METRIC_LABEL_RE = re.compile(
    r"(?:Counter|Histogram|Gauge)\s*\([^)]*?\(([^)]*?)\)",
    re.IGNORECASE | re.DOTALL,
)
CS_LABEL_RE = re.compile(r"WithLabels\s*\(([^)]*)\)", re.IGNORECASE | re.DOTALL)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        *root.glob("peerliv-agents/health-nav/app/**/*.py"),
        *root.glob("peerliv-agents/shared/**/*.py"),
        *root.glob("peerliv-agents/moderation/app/**/*.py"),
        *root.glob("peerliv-agents/engagement/app/**/*.py"),
        *root.glob("peerliv-app/src/api/**/*.cs"),
        *root.glob("scripts/**/*.py"),
    ]
    candidates = [
        path for path in candidates
        if ".venv" not in path.parts and "site-packages" not in path.parts
    ]
    failures: list[str] = []
    for path in candidates:
        text = path.read_text(encoding="utf-8", errors="ignore")
        labels = _python_metric_labels(text) | _csharp_metric_labels(text)
        for label in labels:
            normalized = label.strip().strip('"').strip("'")
            lowered = normalized.lower()
            if lowered in SUSPICIOUS or any(term in lowered for term in SUSPICIOUS):
                failures.append(f"{path}: suspicious Prometheus label '{normalized}'")
            elif lowered and lowered not in ALLOWED_LABELS:
                failures.append(f"{path}: label '{normalized}' is not in the bounded allowlist")

    if failures:
        print("Prometheus label review failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Prometheus label review passed.")
    return 0


def _python_metric_labels(text: str) -> set[str]:
    labels: set[str] = set()
    for match in METRIC_LABEL_RE.finditer(text):
        labels.update(re.findall(r"['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", match.group(1)))
    return labels


def _csharp_metric_labels(text: str) -> set[str]:
    labels: set[str] = set()
    for match in CS_LABEL_RE.finditer(text):
        labels.update(re.findall(r"['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", match.group(1)))
    return labels


if __name__ == "__main__":
    sys.exit(main())
