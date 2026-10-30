import logging
import os
from contextlib import nullcontext
from typing import Any, Callable

from shared.observability_policy import langsmith_enabled_by_policy

try:
    from langsmith import traceable as _langsmith_traceable
    from langsmith.run_helpers import tracing_context as _langsmith_tracing_context
except Exception:  # pragma: no cover
    _langsmith_traceable = None
    _langsmith_tracing_context = None

logger = logging.getLogger(__name__)
TRUE_VALUES = {"1", "true", "yes", "on"}


def _is_truthy(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in TRUE_VALUES


def configure_langsmith_environment(settings: Any) -> bool:
    requested = langsmith_enabled_by_policy(
        _is_truthy(getattr(settings, "langsmith_tracing", False))
    )
    api_key = getattr(settings, "langsmith_api_key", "")
    enabled = requested and bool(api_key)

    if api_key:
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key   # ← ADD THIS LINE

    project = getattr(settings, "langsmith_project", "")
    endpoint = getattr(settings, "langsmith_endpoint", "")
    if project:
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project   # ← ADD THIS LINE
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint  # ← ADD THIS LINE

    tracing_value = "true" if enabled else "false"
    os.environ["LANGSMITH_TRACING"]    = tracing_value
    os.environ["LANGSMITH_TRACING_V2"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value

    if requested and not enabled:
        logger.warning(
            "LangSmith tracing requested but not fully configured; tracing disabled."
        )

    logger.info(
        "LangSmith configure_langsmith_environment enabled=%s project=%s key_length=%d",
        enabled, project, len(api_key)
    )

    return enabled


def langsmith_run_context(settings: Any):
    enabled = configure_langsmith_environment(settings)
    if not enabled or _langsmith_tracing_context is None:
        return nullcontext()
    return _langsmith_tracing_context(
        project_name=getattr(settings, "langsmith_project", None) or None,
        enabled=True,
    )


def traceable(*args: Any, **kwargs: Any) -> Callable:
    if _langsmith_traceable is None:
        return _identity_traceable
    return _langsmith_traceable(*args, **kwargs)


def _identity_traceable(func: Callable | None = None, **_: Any) -> Callable:
    def decorator(wrapped: Callable) -> Callable:
        return wrapped

    if func is not None:
        return func
    return decorator
