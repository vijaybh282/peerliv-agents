from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any


_context: ContextVar[dict[str, Any]] = ContextVar("peerliv_log_context", default={})


def bind_log_context(**fields: Any):
    merged = {**_context.get(), **fields}
    return _context.set(merged)


def reset_log_context(token) -> None:
    _context.reset(token)


def current_log_context() -> dict[str, Any]:
    return _context.get()


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        context = current_log_context()
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": context.get("trace_id"),
            "user_id": context.get("user_id"),
            "intent": context.get("intent"),
            "handler": context.get("handler"),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_json_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
