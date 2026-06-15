from __future__ import annotations

from decimal import Decimal
import logging

from .pricing import PricingConfig, load_pricing
from .schemas import CostBreakdown, TokenUsage

logger = logging.getLogger(__name__)
ONE_MILLION = Decimal("1000000")


def cost_for_usage(
    provider: str | TokenUsage,
    model: str | PricingConfig | None = None,
    deployment: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    pricing: PricingConfig | None = None,
) -> CostBreakdown:
    if isinstance(provider, TokenUsage):
        usage = provider
        if isinstance(model, PricingConfig):
            pricing = model
    else:
        usage = TokenUsage(
            provider=provider,
            model=str(model or ""),
            deployment=deployment,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    pricing = pricing or load_pricing()
    raw_provider = usage.provider
    raw_model = usage.model
    match = pricing.find_rate_match(
        provider=usage.provider,
        model=usage.model,
        deployment=usage.deployment,
    )
    if match is None:
        logger.warning(
            "Missing AI pricing provider=%s model=%s deployment=%s",
            usage.provider,
            usage.model,
            usage.deployment,
        )
        return CostBreakdown(
            input_cost_usd=Decimal("0"),
            output_cost_usd=Decimal("0"),
            total_cost_usd=Decimal("0"),
            currency=pricing.currency,
            pricing_version=pricing.pricing_version,
            pricing_missing=True,
            pricing_source="missing",
            normalized_provider=usage.provider,
            normalized_model=usage.model,
            raw_provider=raw_provider,
            raw_model=raw_model,
        )

    rate = match.rate
    input_cost = Decimal(max(0, usage.input_tokens)) * rate.input_per_1m_tokens / ONE_MILLION
    output_cost = Decimal(max(0, usage.output_tokens)) * rate.output_per_1m_tokens / ONE_MILLION
    return CostBreakdown(
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        total_cost_usd=input_cost + output_cost,
        currency=pricing.currency,
        pricing_version=pricing.pricing_version,
        pricing_missing=False,
        pricing_source=match.source,
        normalized_provider=match.normalized_provider,
        normalized_model=match.normalized_model,
        raw_provider=raw_provider,
        raw_model=raw_model,
    )
