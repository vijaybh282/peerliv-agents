import hashlib
import logging
import os
from contextlib import nullcontext
from typing import Any, Callable, Literal

from app.config import settings

logger = logging.getLogger(__name__)

try:
    from langsmith import traceable as _langsmith_traceable
    from langsmith.run_helpers import tracing_context as _langsmith_tracing_context
except Exception:  # pragma: no cover - fallback only matters when dependency is absent.
    _langsmith_traceable = None
    _langsmith_tracing_context = None


TRUE_VALUES = {"1", "true", "yes", "on"}
TraceKind = Literal["runtime", "eval"]
_missing_config_warned = False


def configure_langsmith_environment() -> bool:
    """Configure LangSmith from environment settings and return enabled state."""
    global _missing_config_warned

    requested = _is_truthy(settings.langsmith_tracing)
    enabled = requested and bool(settings.langsmith_api_key)

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    runtime_project = get_langsmith_project("runtime")
    if runtime_project:
        os.environ["LANGSMITH_PROJECT"] = runtime_project
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint

    tracing_value = "true" if enabled else "false"
    os.environ["LANGSMITH_TRACING"] = tracing_value
    os.environ["LANGSMITH_TRACING_V2"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value

    if requested and not enabled and not _missing_config_warned:
        _missing_config_warned = True
        logger.warning(
            "LangSmith tracing was requested but LANGSMITH_API_KEY is not configured; tracing is disabled."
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

    return {
        "run_name": f"peerliv-agent-{trace_kind}-workflow",
        "tags": build_langsmith_tags(trace_kind, extra_tags),
        "metadata": {
            "service": "peerliv-agent",
            "environment": settings.app_env,
            "trace_kind": trace_kind,
            "langsmith_project": get_langsmith_project(trace_kind),
            "trace_id": trace_id,
            "conversation_id": getattr(request, "conversation_id", None),
            "community_id": getattr(request, "community_id", None),
            "user_hash": hash_identifier(getattr(request, "user_id", None)),
            "message_length": len(getattr(request, "message", "") or ""),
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


def get_langsmith_project(trace_kind: TraceKind = "runtime") -> str:
    if trace_kind == "eval":
        return settings.langsmith_evals_project or f"peerliv-evals-{settings.app_env}"
    return settings.langsmith_runtime_project or f"peerliv-agent-{settings.app_env}"


def build_langsmith_tags(
    trace_kind: TraceKind = "runtime",
    extra_tags: list[str] | None = None,
) -> list[str]:
    return [
        "peerliv",
        "agent-service",
        f"env:{settings.app_env}",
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
