from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRate:
    provider: str
    model: str
    deployment: str | None
    input_per_1m_tokens: Decimal
    output_per_1m_tokens: Decimal


@dataclass(frozen=True)
class PricingConfig:
    currency: str
    pricing_version: str
    rates: tuple[ModelRate, ...]

    def find_rate(
        self,
        *,
        provider: str,
        model: str,
        deployment: str | None = None,
    ) -> ModelRate | None:
        provider = (provider or "").strip()
        model = (model or "").strip()
        deployment = (deployment or "").strip() or None

        deployment_matches = [
            rate for rate in self.rates
            if rate.provider == provider
            and rate.model == model
            and rate.deployment
            and rate.deployment == deployment
        ]
        if deployment_matches:
            return deployment_matches[0]

        model_matches = [
            rate for rate in self.rates
            if rate.provider == provider and rate.model == model
        ]
        return model_matches[0] if model_matches else None


@lru_cache(maxsize=4)
def load_pricing(path: str | Path | None = None) -> PricingConfig:
    config_path = Path(path) if path else _repo_root() / "config" / "ai_pricing.yaml"
    raw = _load_yaml(config_path)
    rates: list[ModelRate] = []
    for provider, provider_rates in (raw.get("rates") or {}).items():
        for model_key, model_rate in (provider_rates or {}).items():
            model = str(model_rate.get("model") or model_key)
            deployment = str(model_rate.get("deployment") or "").strip() or None
            rates.append(
                ModelRate(
                    provider=str(provider),
                    model=model,
                    deployment=deployment if deployment != "<fill>" else None,
                    input_per_1m_tokens=_decimal(model_rate.get("inputPer1MTokens")),
                    output_per_1m_tokens=_decimal(model_rate.get("outputPer1MTokens")),
                )
            )

    return PricingConfig(
        currency=str(raw.get("currency") or "USD"),
        pricing_version=str(raw.get("pricingVersion") or raw.get("effectiveFrom") or "unknown"),
        rates=tuple(rates),
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read PeerLiv AI pricing config") from exc

    if not path.exists():
        logger.warning("AI pricing config missing path=%s", path)
        return {"currency": "USD", "effectiveFrom": "missing", "rates": {}}

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"AI pricing config must be a mapping: {path}")
    return loaded


def _decimal(value: Any) -> Decimal:
    if value is None:
        return Decimal("0")
    return Decimal(str(value))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
