"""Service-to-service token validation shared by every agent.

All agents authenticate callers with a shared secret in the ``x-service-token``
header. The previous per-service copies treated an unset ``SERVICE_TOKEN`` as
"allow everyone", which silently disables authentication in any environment
where the secret is missing. This helper keeps that convenience for local
development only.
"""

from __future__ import annotations

import hmac
import logging

from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)

# Environments where running without a configured token is acceptable.
OPEN_ENVIRONMENTS = frozenset({"dev", "local", "test"})


def check_service_token(
    token: str | None,
    *,
    expected: str | None,
    app_env: str | None,
    require_configured: bool = False,
) -> None:
    """Validate the ``x-service-token`` header, raising ``HTTPException`` on failure.

    - A configured ``expected`` token is always enforced, compared in constant time.
    - With no token configured, requests are allowed only when ``app_env`` is one of
      ``OPEN_ENVIRONMENTS``; any other environment fails closed with 503.
    - ``require_configured`` is for destructive operations (for example recreating a
      vector collection). Those need a configured token even in an open environment.
    """
    if expected:
        provided = (token or "").encode("utf-8")
        if not provided or not hmac.compare_digest(provided, expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid service token")
        return

    if require_configured:
        raise HTTPException(
            status_code=503,
            detail="SERVICE_TOKEN must be configured to use this operation",
        )

    if (app_env or "").strip().lower() in OPEN_ENVIRONMENTS:
        return

    logger.error("Rejecting request: SERVICE_TOKEN is not configured and app_env=%r", app_env)
    raise HTTPException(status_code=503, detail="Service authentication is not configured")
