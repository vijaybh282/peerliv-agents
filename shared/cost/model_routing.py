from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRoute:
    agent: str
    step: str
    tier: str
    provider: str
    model: str
    deployment: str | None
    primary_model: str | None = None
    primary_deployment: str | None = None
    escalation_model: str | None = None
    escalation_deployment: str | None = None
    confidence_below: float | None = None
    escalate_on_dangerous_dimension: bool = False


@lru_cache(maxsize=4)
def load_model_routing(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else _repo_root() / "config" / "model_routing.yaml"
    try:
        import yaml
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read PeerLiv model routing config") from exc

    if not config_path.exists():
        logger.warning("Model routing config missing path=%s", config_path)
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return loaded if isinstance(loaded, dict) else {}


def route_for(
    agent: str,
    step: str,
    *,
    fallback_model: str = "gpt-4o-mini",
    fallback_deployment: str | None = None,
) -> ModelRoute:
    """Resolve the model for a step.

    The deployment is the environment variable named by ``deploymentEnv`` in the routing config
    if it is set, then ``fallback_deployment`` if given, then the model name. The model name is
    only a sensible deployment name if a deployment happens to be called that, so callers that
    know their configured deployment should pass it.
    """
    config = (load_model_routing().get(agent) or {}).get(step) or {}
    if not config:
        logger.warning("Missing model routing config agent=%s step=%s", agent, step)

    provider = str(config.get("provider") or "azure_openai")
    tier = str(config.get("tier") or "cheap")
    model = str(config.get("model") or config.get("primaryModel") or fallback_model)
    deployment = _deployment(config.get("deploymentEnv"), fallback_deployment or model)
    primary_model = config.get("primaryModel")
    escalation_model = config.get("escalationModel")
    escalate_when = config.get("escalateWhen") or {}

    return ModelRoute(
        agent=agent,
        step=step,
        tier=tier,
        provider=provider,
        model=model,
        deployment=deployment,
        primary_model=str(primary_model) if primary_model else None,
        primary_deployment=_deployment(config.get("primaryDeploymentEnv"), primary_model),
        escalation_model=str(escalation_model) if escalation_model else None,
        escalation_deployment=_deployment(config.get("escalationDeploymentEnv"), escalation_model),
        confidence_below=(
            float(escalate_when["confidenceBelow"])
            if "confidenceBelow" in escalate_when
            else None
        ),
        escalate_on_dangerous_dimension=bool(escalate_when.get("dangerousDimension")),
    )


def _deployment(env_name: Any, default: Any) -> str | None:
    if env_name:
        value = os.getenv(str(env_name), "").strip()
        if value:
            return value
    return str(default).strip() if default else None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
