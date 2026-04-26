from collections.abc import Callable
from functools import wraps
from typing import Any

from shared.config_base import PeerLivBaseSettings


def configure_langsmith(settings: PeerLivBaseSettings) -> dict[str, Any]:
    return {
        "enabled": settings.langsmith_tracing,
        "project": settings.langsmith_project,
        "endpoint": settings.langsmith_endpoint,
    }


def traceable(name: str) -> Callable:
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        wrapper._trace_name = name  # type: ignore[attr-defined]
        return wrapper

    return decorator
