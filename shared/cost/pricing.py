from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
import logging
from pathlib import Path
import re
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRate:
    provider: str
    model: str
    deployment: str | None
    input_per_1m_tokens: Decimal
    output_per_1m_tokens: Decimal
    aliases: tuple[str, ...] = ()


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
        raw_provider = (provider or "").strip()
        raw_model = (model or "").strip()
        deployment = (deployment or "").strip() or None

        exact = self._find_exact(raw_provider, raw_model, deployment)
        if exact:
            return exact

        normalized_provider = normalize_provider(raw_provider)
        normalized_model = normalize_model(raw_model)
        normalized = self._find_exact(normalized_provider, normalized_model, deployment)
        if normalized:
            return normalized

        aliases = self._find_alias(normalized_provider, raw_model, deployment)
        if aliases:
            return aliases

        return self._find_alias(normalized_provider, normalized_model, deployment)

    def _find_exact(
        self,
        provider: str,
        model: str,
        deployment: str | None,
    ) -> ModelRate | None:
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

    def _find_alias(
        self,
        provider: str,
        model: str,
        deployment: str | None,
    ) -> ModelRate | None:
        deployment_matches = [
            rate for rate in self.rates
            if rate.provider == provider
            and model in rate.aliases
            and rate.deployment
            and rate.deployment == deployment
        ]
        if deployment_matches:
            return deployment_matches[0]

        model_matches = [
            rate for rate in self.rates
            if rate.provider == provider and model in rate.aliases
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
            aliases = _aliases(model_rate.get("aliases") or ())
            rates.append(
                ModelRate(
                    provider=normalize_provider(str(provider)),
                    model=normalize_model(model),
                    deployment=deployment if deployment != "<fill>" else None,
                    input_per_1m_tokens=_decimal(model_rate.get("inputPer1MTokens")),
                    output_per_1m_tokens=_decimal(model_rate.get("outputPer1MTokens")),
                    aliases=aliases,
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


def _aliases(values: Any) -> tuple[str, ...]:
    aliases: list[str] = []
    alias_values = values if isinstance(values, (list, tuple, set)) else ()
    for value in alias_values:
        raw = str(value).strip().lower()
        normalized = normalize_model(raw)
        for alias in (raw, normalized):
            if alias and alias not in aliases:
                aliases.append(alias)
    return tuple(aliases)


def normalize_provider(provider: str | None) -> str:
    normalized = (provider or "").strip().lower().replace("-", "_").replace(" ", "_")
    compact = normalized.replace("_", "")
    if compact in {"azure", "azureopenai"}:
        return "azure_openai"
    if compact in {"anthropic", "claude"}:
        return "anthropic"
    return normalized


def normalize_model(model: str | None) -> str:
    normalized = (model or "").strip().lower()
    if re.fullmatch(r"gpt-4\.1-mini-\d{4}-\d{2}-\d{2}", normalized):
        return "gpt-4.1-mini"
    if normalized.startswith("text-embedding-3-small-"):
        return "text-embedding-3-small"
    return normalized


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
