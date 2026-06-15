from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class TokenUsage:
    provider: str
    model: str
    deployment: str | None
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass(frozen=True)
class CostBreakdown:
    input_cost_usd: Decimal
    output_cost_usd: Decimal
    total_cost_usd: Decimal
    currency: str
    pricing_version: str
    pricing_missing: bool = False
    pricing_source: str = "missing"
    normalized_provider: str = "unknown"
    normalized_model: str = "unknown"
    raw_provider: str = "unknown"
    raw_model: str = "unknown"
