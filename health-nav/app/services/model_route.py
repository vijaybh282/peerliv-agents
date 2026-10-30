"""Model routing for health-nav steps."""

from __future__ import annotations

from app.config import settings
from shared.cost.model_routing import ModelRoute, route_for


def health_nav_route(step: str, *, fallback_model: str = "gpt-4o-mini") -> ModelRoute:
    """The route for a health-nav step.

    config/model_routing.yaml names a deployment variable per step (for example
    AZURE_OPENAI_MINI_DEPLOYMENT). When that variable is not set, use the deployment this service is
    configured with (AZURE_OPENAI_DEPLOYMENT) instead of the model name. The model name, such as
    "gpt-4o-mini", is only a valid deployment name if a deployment happens to be called that; when it
    is not, every model call fails and the agent answers with its generic fallback.
    """
    return route_for(
        "health-nav",
        step,
        fallback_model=fallback_model,
        fallback_deployment=settings.azure_openai_deployment or None,
    )
