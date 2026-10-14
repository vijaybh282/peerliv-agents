import hashlib
import inspect
import logging
import os
from contextlib import nullcontext
from functools import wraps
from typing import Any, Callable

from app.config import settings as _default_settings
from shared.observability_policy import langsmith_enabled_by_policy

try:
    from langsmith import traceable as _langsmith_traceable
    from langsmith.run_helpers import tracing_context as _langsmith_tracing_context
except Exception:  # pragma: no cover
    _langsmith_traceable = None
    _langsmith_tracing_context = None

logger = logging.getLogger(__name__)

TRUE_VALUES = {"1", "true", "yes", "on"}
_missing_config_warned = False


def configure_langsmith_environment(cfg: Any = None) -> bool:
    """Configure LangSmith and LangChain env vars before traced imports run."""
    global _missing_config_warned

    s = cfg if cfg is not None else _default_settings
    requested = langsmith_enabled_by_policy(
        _is_truthy(getattr(s, "langsmith_tracing", "false"))
    )
    api_key = (getattr(s, "langsmith_api_key", "") or "").strip()
    project = (getattr(s, "langsmith_project", "") or "").strip()
    endpoint = (getattr(s, "langsmith_endpoint", "") or "").strip()
    enabled = requested and bool(api_key)

    if api_key:
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key

    if project:
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project

    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint

    tracing_value = "true" if enabled else "false"
    os.environ["LANGSMITH_TRACING"] = tracing_value
    os.environ["LANGSMITH_TRACING_V2"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value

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
            project,
            len(api_key),
        )

    return enabled


def langsmith_run_context(cfg: Any = None):
    s = cfg if cfg is not None else _default_settings
    if not configure_langsmith_environment(s) or _langsmith_tracing_context is None:
        return nullcontext()

    return _langsmith_tracing_context(
        project_name=getattr(s, "langsmith_project", None) or None,
        enabled=True,
    )


def traceable(*args: Any, **kwargs: Any) -> Callable:
    if _langsmith_traceable is None:
        return _identity_traceable

    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return _preserve_signature(args[0], _langsmith_traceable(args[0]))

    langsmith_decorator = _langsmith_traceable(*args, **kwargs)

    def decorator(func: Callable) -> Callable:
        return _preserve_signature(func, langsmith_decorator(func))

    return decorator


def safe_trace_fields(
    *,
    caller: str | None = None,
    user_id: int | str | None = None,
    query: str | None = None,
    message: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "service": "peerliv-mcp-server",
        "environment": _default_settings.app_env,
        "caller": caller,
        "user_hash": hash_identifier(user_id),
        "query_length": len(query or "") if query is not None else None,
        "message_length": len(message or "") if message is not None else None,
        **extra,
    }


def add_current_run_metadata(metadata: dict[str, Any]) -> None:
    try:
        from langsmith.run_helpers import get_current_run_tree

        run = get_current_run_tree()
        if run is not None:
            run.add_metadata(metadata)
    except Exception:
        pass


def summarize_collection_output(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        return {"result_type": "list", "result_count": len(value)}
    if isinstance(value, dict):
        return {
            "result_type": "dict",
            "result_keys": sorted(str(key) for key in value.keys()),
        }
    return {"result_type": type(value).__name__}


def summarize_text_output(value: Any) -> dict[str, Any]:
    text = value if isinstance(value, str) else str(value)
    return {"result_type": "text", "result_length": len(text or "")}


def hash_identifier(value: int | str | None) -> str | None:
    if value is None or value == "":
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def _identity_traceable(func: Callable | None = None, **_: Any) -> Callable:
    def decorator(wrapped: Callable) -> Callable:
        return wrapped

    if func is not None:
        return func
    return decorator


def _preserve_signature(original: Callable, wrapped: Callable) -> Callable:
    traced = wraps(original)(wrapped)
    traced.__signature__ = inspect.signature(original)  # type: ignore[attr-defined]
    return traced


def _is_truthy(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in TRUE_VALUES
