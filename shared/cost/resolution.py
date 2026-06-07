from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ResolutionDefinition:
    agent: str
    definition: str
    signal_source: str


RESOLUTION_DEFINITIONS: dict[str, ResolutionDefinition] = {
    "health-nav": ResolutionDefinition(
        agent="health-nav",
        definition="Grounded useful answer, not no-result/fallback-only, and not an immediate repeated same-intent query.",
        signal_source="health-nav trace metadata: resolved, noResult, resolutionReason.",
    ),
    "moderation": ResolutionDefinition(
        agent="moderation",
        definition="AI moderation decision was not overturned by human review.",
        signal_source="moderation_review HITL labels: agreed/human_decision.",
    ),
    "engagement": ResolutionDefinition(
        agent="engagement",
        definition="Outreach led to an attributable reply/conversion on the targeted post.",
        signal_source="engagement outcome tracking: targetPostId/targetUserId reply conversion.",
    ),
}


def cost_per_resolved(total_cost_usd: Decimal, resolved_count: int | None) -> Decimal | None:
    if not resolved_count:
        return None
    return total_cost_usd / Decimal(resolved_count)
