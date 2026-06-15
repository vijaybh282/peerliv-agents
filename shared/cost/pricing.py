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
class ModelDeployment:
    provider: str
    model: str


@dataclass(frozen=True)
class NormalizedModel:
    raw_model: str
    normalized_model: str
    deployment: str | None
    provider: str | None = None
    source: str = "normalized_model"


@dataclass(frozen=True)
class PricingMatch:
    rate: ModelRate
    source: str
    normalized_provider: str
    normalized_model: str


@dataclass(frozen=True)
class PricingConfig:
    currency: str
    pricing_version: str
    rates: tuple[ModelRate, ...]
    model_deployment_map: dict[str, ModelDeployment] | None = None

    def find_rate(
        self,
        *,
        provider: str,
        model: str,
        deployment: str | None = None,
    ) -> ModelRate | None:
        match = self.find_rate_match(provider=provider, model=model, deployment=deployment)
        return match.rate if match else None

    def find_rate_match(
        self,
        *,
        provider: str,
        model: str,
        deployment: str | None = None,
    ) -> PricingMatch | None:
        raw_provider = (provider or "").strip()
        raw_model = (model or "").strip()
        deployment = (deployment or "").strip() or None
        deployment_map = self.model_deployment_map or {}

        exact = self._find_exact(raw_provider, raw_model, deployment)
        if exact:
            return PricingMatch(exact, "exact_raw", raw_provider, raw_model)

        normalized_provider = normalize_provider(raw_provider)
        normalized = normalize_model(
            raw_model,
            deployment=deployment,
            deployment_map=deployment_map,
        )
        normalized_provider = normalized.provider or normalized_provider
        normalized_model = normalized.normalized_model
        normalized = self._find_exact(normalized_provider, normalized_model, deployment)
        if normalized:
            return PricingMatch(normalized, "normalized_model", normalized_provider, normalized_model)

        mapped = deployment_map.get(_deployment_key(raw_model)) or deployment_map.get(_deployment_key(deployment))
        if mapped:
            mapped_rate = self._find_exact(mapped.provider, mapped.model, deployment)
            if mapped_rate:
                return PricingMatch(mapped_rate, "deployment_mapping", mapped.provider, mapped.model)

        aliases = self._find_alias(normalized_provider, normalized_model, deployment)
        if aliases:
            return PricingMatch(aliases, "normalized_alias", normalized_provider, aliases.model)

        raw_alias = self._find_alias(normalized_provider, raw_model.lower(), deployment)
        if raw_alias:
            return PricingMatch(raw_alias, "raw_model_alias", normalized_provider, raw_alias.model)

        return None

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
    deployment_map = _deployment_map(raw.get("modelDeploymentMap") or {})
    rates: list[ModelRate] = []
    for provider, provider_rates in (raw.get("rates") or {}).items():
        for model_key, model_rate in (provider_rates or {}).items():
            model = str(model_rate.get("model") or model_key)
            deployment = str(model_rate.get("deployment") or "").strip() or None
            aliases = _aliases(model_rate.get("aliases") or ())
            rates.append(
                ModelRate(
                    provider=normalize_provider(str(provider)),
                    model=_normalize_model_name(model),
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
        model_deployment_map=deployment_map,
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
        normalized = _normalize_model_name(raw)
        for alias in (raw, normalized):
            if alias and alias not in aliases:
                aliases.append(alias)
    return tuple(aliases)


def _deployment_map(values: Any) -> dict[str, ModelDeployment]:
    if not isinstance(values, dict):
        return {}

    mapped: dict[str, ModelDeployment] = {}
    for deployment, entry in values.items():
        if not isinstance(entry, dict):
            continue
        provider = normalize_provider(str(entry.get("provider") or ""))
        model = _normalize_model_name(str(entry.get("model") or ""))
        if provider == "unknown" or model == "unknown":
            continue
        mapped[_deployment_key(deployment)] = ModelDeployment(provider=provider, model=model)
    return mapped


def normalize_provider(provider: str | None) -> str:
    normalized = (provider or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return "unknown"
    compact = normalized.replace("_", "")
    if compact in {"azure", "azureopenai"}:
        return "azure_openai"
    if compact == "openai":
        return "openai"
    if compact in {"anthropic", "claude"}:
        return "anthropic"
    return normalized


def normalize_model(
    raw_model: str | None,
    deployment: str | None = None,
    metadata: dict[str, Any] | None = None,
    deployment_map: dict[str, ModelDeployment] | None = None,
) -> NormalizedModel:
    metadata = metadata or {}
    deployment_map = deployment_map or {}
    raw = _first_text(
        raw_model,
        metadata.get("model"),
        metadata.get("model_name"),
        metadata.get("ls_model_name"),
        metadata.get("deployment"),
        metadata.get("azure_deployment"),
        deployment,
    )
    deployment_value = _first_text(
        deployment,
        metadata.get("deployment"),
        metadata.get("azure_deployment"),
        metadata.get("deployment_name"),
    )

    mapped = deployment_map.get(_deployment_key(raw)) or deployment_map.get(_deployment_key(deployment_value))
    if mapped:
        return NormalizedModel(
            raw_model=raw or "unknown",
            normalized_model=mapped.model,
            deployment=deployment_value,
            provider=mapped.provider,
            source="deployment_mapping",
        )

    return NormalizedModel(
        raw_model=raw or "unknown",
        normalized_model=_normalize_model_name(raw),
        deployment=deployment_value,
        source="normalized_model",
    )


def _normalize_model_name(model: str | None) -> str:
    normalized = (model or "").strip().lower()
    if not normalized:
        return "unknown"
    if re.fullmatch(r"gpt-4\.1-mini-\d{4}-\d{2}-\d{2}", normalized):
        return "gpt-4.1-mini"
    if re.fullmatch(r"gpt-4o-mini-\d{4}-\d{2}-\d{2}", normalized) or normalized.startswith("gpt-4o-mini-"):
        return "gpt-4o-mini"
    if normalized.startswith("text-embedding-3-small-"):
        return "text-embedding-3-small"
    return normalized


def _first_text(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"unknown", "none", "null"}:
            return text
    return None


def _deployment_key(value: Any) -> str:
    return str(value or "").strip().lower()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
