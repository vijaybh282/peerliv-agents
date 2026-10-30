"""Provider policy for PeerLiv's controlled observability migration."""

from __future__ import annotations

import os
from dataclasses import dataclass


VALID_MODES = frozenset({"dual", "azure", "langsmith", "disabled"})


@dataclass(frozen=True)
class ObservabilityPolicy:
    mode: str | None

    @classmethod
    def from_environment(cls) -> "ObservabilityPolicy":
        raw = os.getenv("PEERLIV_OBSERVABILITY_MODE", "").strip().lower()
        if not raw:
            return cls(mode=None)
        if raw not in VALID_MODES:
            allowed = ", ".join(sorted(VALID_MODES))
            raise ValueError(f"Invalid PEERLIV_OBSERVABILITY_MODE; expected one of: {allowed}")
        return cls(mode=raw)

    def allows_azure(self, requested: bool) -> bool:
        if self.mode is None:
            return requested
        return requested and self.mode in {"azure", "dual"}

    def allows_langsmith(self, requested: bool) -> bool:
        if self.mode is None:
            return requested
        return requested and self.mode in {"langsmith", "dual"}


def azure_enabled_by_policy(requested: bool) -> bool:
    return ObservabilityPolicy.from_environment().allows_azure(requested)


def langsmith_enabled_by_policy(requested: bool) -> bool:
    return ObservabilityPolicy.from_environment().allows_langsmith(requested)
