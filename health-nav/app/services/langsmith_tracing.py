import hashlib
import logging
import os
from contextlib import nullcontext
from typing import Any, Callable, Literal

from app.config import settings as _default_settings
from shared.observability_policy import langsmith_enabled_by_policy

logger = logging.getLogger(__name__)

try:
    from langsmith import traceable as _langsmith_traceable
    from langsmith.run_helpers import tracing_context as _langsmith_tracing_context
except Exception:  # pragma: no cover
    _langsmith_traceable = None
    _langsmith_tracing_context = None


TRUE_VALUES = {"1", "true", "yes", "on"}
TraceKind = Literal["runtime", "eval"]
_missing_config_warned = False


def configure_langsmith_environment(cfg=None) -> bool:
    """
    Configure LangSmith from settings and return enabled state.

    Accepts an optional settings object. Falls back to the module-level
    settings if not provided. Called with configure_langsmith_environment()
    or configure_langsmith_environment(settings) — both work.
    """
    global _missing_config_warned

    s = cfg if cfg is not None else _default_settings

    requested = langsmith_enabled_by_policy(
        _is_truthy(getattr(s, "langsmith_tracing", "false"))
    )
    api_key   = (getattr(s, "langsmith_api_key",  None) or "").strip()
    endpoint  = (getattr(s, "langsmith_endpoint", None) or "").strip()
    enabled   = requested and bool(api_key)

    # ── Set both LANGSMITH_* and LANGCHAIN_* variable names ──────────────────
    # LangGraph internals still check the old LANGCHAIN_* names.
    # Both must be set or tracing silently does nothing in production.
    if api_key:
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key          # ← old name required

    runtime_project = get_langsmith_project("runtime", s)
    if runtime_project:
        os.environ["LANGSMITH_PROJECT"] = runtime_project
        os.environ["LANGCHAIN_PROJECT"] = runtime_project  # ← old name required

    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint        # ← old name required

    tracing_value = "true" if enabled else "false"
    os.environ["LANGSMITH_TRACING"]    = tracing_value
    os.environ["LANGSMITH_TRACING_V2"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value     # ← old name required

    if requested and not enabled and not _missing_config_warned:
        _missing_config_warned = True
        logger.warning(
            "LangSmith tracing requested but LANGSMITH_API_KEY is not configured; "
            "tracing is disabled."
        )

    if enabled:
        logger.info(
            "LangSmith configured enabled=%s project=%s key_length=%d",
            enabled,
            runtime_project,
            len(api_key),
        )

    return enabled


def build_langsmith_config(
    request: Any,
    trace_id: str,
    *,
    trace_kind: TraceKind = "runtime",
    extra_tags: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not configure_langsmith_environment():
        return {}

    s = _default_settings
    return {
        "run_name": f"peerliv-agent-{trace_kind}-workflow",
        "tags": build_langsmith_tags(trace_kind, extra_tags),
        "metadata": {
            "service":            "peerliv-agent",
            "environment":        s.app_env,
            "trace_kind":         trace_kind,
            "langsmith_project":  get_langsmith_project(trace_kind),
            "trace_id":           trace_id,
            "conversation_id":    getattr(request, "conversation_id", None),
            "community_id":       getattr(request, "community_id", None),
            "user_hash":          hash_identifier(getattr(request, "user_id", None)),
            "message_length":     len(getattr(request, "message", "") or ""),
            "has_recent_context": bool(getattr(request, "recent_context", None)),
            **(extra_metadata or {}),
        },
    }


def langsmith_run_context(trace_kind: TraceKind = "runtime"):
    if not configure_langsmith_environment() or _langsmith_tracing_context is None:
        return nullcontext()

    return _langsmith_tracing_context(
        project_name=get_langsmith_project(trace_kind),
        enabled=True,
    )


def get_langsmith_project(
    trace_kind: TraceKind = "runtime",
    cfg=None,
) -> str:
    s = cfg if cfg is not None else _default_settings
    if trace_kind == "eval":
        return (
            getattr(s, "langsmith_evals_project", None)
            or f"peerliv-evals-{s.app_env}"
        )
    return (
        getattr(s, "langsmith_runtime_project", None)
        or f"peerliv-agent-{s.app_env}"
    )


def build_langsmith_tags(
    trace_kind: TraceKind = "runtime",
    extra_tags: list[str] | None = None,
) -> list[str]:
    return [
        "peerliv",
        "agent-service",
        f"env:{_default_settings.app_env}",
        trace_kind,
        *(extra_tags or []),
    ]


def traceable(*args: Any, **kwargs: Any) -> Callable:
    if _langsmith_traceable is None:
        return _identity_traceable
    return _langsmith_traceable(*args, **kwargs)


def hash_identifier(value: str | None) -> str | None:
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def safe_trace_fields(
    *,
    trace_id: str | None = None,
    user_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "user_hash": hash_identifier(user_id),
        **extra,
    }


def summarize_text_output(value: Any) -> dict[str, Any]:
    text = value if isinstance(value, str) else str(value)
    return {
        "output_length": len(text or ""),
        "empty": not bool(text),
    }


def _identity_traceable(func: Callable | None = None, **_: Any) -> Callable:
    def decorator(wrapped: Callable) -> Callable:
        return wrapped

    if func is not None:
        return func
    return decorator


def _is_truthy(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in TRUE_VALUES

