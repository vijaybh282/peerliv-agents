from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Protocol

logger = logging.getLogger(__name__)
AGENTS = ("health-nav", "moderation", "engagement", "eval")


@dataclass(frozen=True)
class AgentBudget:
    agent: str
    soft_usd_per_day: float | None
    hard_usd_per_day: float | None
    enforcement_enabled: bool = False


class CostEnforcementHook(Protocol):
    def on_hard_budget_exceeded(
        self,
        *,
        agent: str,
        day: str,
        spend_usd: float,
        budget: AgentBudget,
    ) -> None:
        ...


class NoOpCostEnforcementHook:
    def on_hard_budget_exceeded(
        self,
        *,
        agent: str,
        day: str,
        spend_usd: float,
        budget: AgentBudget,
    ) -> None:
        logger.warning(
            "AI cost hard budget exceeded agent=%s day=%s spend_usd=%.6f hard_usd=%.6f enforcement=noop",
            agent,
            day,
            spend_usd,
            budget.hard_usd_per_day or 0,
        )


def load_budgets() -> dict[str, AgentBudget]:
    return {agent: _budget(agent) for agent in AGENTS}


def budget_status(agent: str, day: str, spend_usd: float, budget: AgentBudget | None) -> str:
    if budget is None or (
        budget.soft_usd_per_day in (None, 0)
        and budget.hard_usd_per_day in (None, 0)
    ):
        return "not_configured"
    if budget.hard_usd_per_day and spend_usd >= budget.hard_usd_per_day:
        return "hard_exceeded"
    if budget.soft_usd_per_day and spend_usd >= budget.soft_usd_per_day:
        return "soft_exceeded"
    return "ok"


def check_budget(
    *,
    agent: str,
    day: str,
    spend_usd: float,
    budgets: dict[str, AgentBudget] | None = None,
    hook: CostEnforcementHook | None = None,
) -> str:
    budgets = budgets or load_budgets()
    budget = budgets.get(agent)
    status = budget_status(agent, day, spend_usd, budget)
    if status == "soft_exceeded":
        logger.warning(
            "AI cost soft budget exceeded agent=%s day=%s spend_usd=%.6f",
            agent,
            day,
            spend_usd,
        )
    if status == "hard_exceeded" and budget is not None:
        (hook or NoOpCostEnforcementHook()).on_hard_budget_exceeded(
            agent=agent,
            day=day,
            spend_usd=spend_usd,
            budget=budget,
        )
    return status


def _budget(agent: str) -> AgentBudget:
    key = agent.upper().replace("-", "_")
    return AgentBudget(
        agent=agent,
        soft_usd_per_day=_float_or_none(os.getenv(f"PEERLIV_BUDGET_{key}_SOFT_USD")),
        hard_usd_per_day=_float_or_none(os.getenv(f"PEERLIV_BUDGET_{key}_HARD_USD")),
        enforcement_enabled=os.getenv(
            f"PEERLIV_BUDGET_{key}_ENFORCEMENT_ENABLED",
            "false",
        ).lower() == "true",
    )


def _float_or_none(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)
