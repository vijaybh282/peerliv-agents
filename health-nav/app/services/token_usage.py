from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

try:
    from langchain_core.callbacks import BaseCallbackHandler
except Exception:  # pragma: no cover - only used when LangChain is unavailable.
    BaseCallbackHandler = object  # type: ignore[misc,assignment]


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


_current_collector: ContextVar["TokenUsageCallback | None"] = ContextVar(
    "peerliv_token_usage_collector",
    default=None,
)


class TokenUsageCallback(BaseCallbackHandler):  # type: ignore[misc]
    def __init__(self) -> None:
        self.usage = TokenUsage()

    def on_llm_end(self, response: Any, **_: Any) -> None:
        prompt_tokens, completion_tokens, total_tokens = _extract_token_usage(response)
        if prompt_tokens:
            self.usage.prompt_tokens += prompt_tokens
        if completion_tokens:
            self.usage.completion_tokens += completion_tokens
        if total_tokens:
            self.usage.total_tokens += total_tokens
        elif prompt_tokens or completion_tokens:
            self.usage.total_tokens += prompt_tokens + completion_tokens


def set_current_token_collector(collector: TokenUsageCallback | None):
    return _current_collector.set(collector)


def reset_current_token_collector(token) -> None:
    _current_collector.reset(token)


def get_current_token_callbacks() -> list[TokenUsageCallback]:
    collector = _current_collector.get()
    return [collector] if collector is not None else []


def _extract_token_usage(response: Any) -> tuple[int, int, int]:
    for candidate in _usage_candidates(response):
        prompt, completion, total = _read_usage_dict(candidate)
        if prompt or completion or total:
            return prompt, completion, total
    return 0, 0, 0


def _usage_candidates(response: Any):
    llm_output = getattr(response, "llm_output", None)
    if isinstance(llm_output, dict):
        yield llm_output.get("token_usage")
        yield llm_output.get("usage")
        yield llm_output

    for generation_group in getattr(response, "generations", []) or []:
        for generation in generation_group or []:
            message = getattr(generation, "message", None)
            if message is None:
                continue
            yield getattr(message, "usage_metadata", None)
            metadata = getattr(message, "response_metadata", None)
            if isinstance(metadata, dict):
                yield metadata.get("token_usage")
                yield metadata.get("usage")
                yield metadata


def _read_usage_dict(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, dict):
        return 0, 0, 0

    prompt = _int_value(value, "prompt_tokens", "input_tokens")
    completion = _int_value(value, "completion_tokens", "output_tokens")
    total = _int_value(value, "total_tokens")
    return prompt, completion, total


def _int_value(value: dict[str, Any], *keys: str) -> int:
    for key in keys:
        raw = value.get(key)
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
    return 0
