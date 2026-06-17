from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass
import time
from typing import Any

from shared.cost.calc import cost_for_usage
from shared.cost.schemas import TokenUsage as CostTokenUsage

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
_current_llm_context: ContextVar[dict[str, str] | None] = ContextVar(
    "peerliv_llm_call_context",
    default=None,
)


class TokenUsageCallback(BaseCallbackHandler):  # type: ignore[misc]
    def __init__(self) -> None:
        self.usage = TokenUsage()
        self.llm_calls: list[dict[str, Any]] = []
        self._call_stack: list[tuple[float, dict[str, str] | None]] = []

    def on_llm_start(self, *_: Any, **__: Any) -> None:
        self._call_stack.append((time.perf_counter(), _current_llm_context.get()))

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

        started_at, context = self._pop_call_context()
        self.llm_calls.append(
            _build_llm_call(
                context,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                started_at,
                failed=False,
            )
        )

    def on_llm_error(self, *_: Any, **__: Any) -> None:
        started_at, context = self._pop_call_context()
        self.llm_calls.append(
            _build_llm_call(context, 0, 0, 0, started_at, failed=True)
        )

    def _pop_call_context(self) -> tuple[float, dict[str, str] | None]:
        if not self._call_stack:
            return time.perf_counter(), _current_llm_context.get()
        return self._call_stack.pop()


def set_current_token_collector(collector: TokenUsageCallback | None):
    return _current_collector.set(collector)


def reset_current_token_collector(token) -> None:
    _current_collector.reset(token)


def get_current_token_callbacks() -> list[TokenUsageCallback]:
    collector = _current_collector.get()
    return [collector] if collector is not None else []


@contextmanager
def llm_call_context(
    purpose: str,
    *,
    model: str,
    deployment: str,
    provider: str = "azure_openai",
    routing_tier: str | None = None,
):
    token = _current_llm_context.set(
        {
            "purpose": purpose,
            "provider": provider,
            "model": model,
            "deployment": deployment,
            "routingTier": routing_tier or "",
        }
    )
    try:
        yield
    finally:
        _current_llm_context.reset(token)


def _build_llm_call(
    context: dict[str, str] | None,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    started_at: float,
    *,
    failed: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": (context or {}).get("model"),
        "deployment": (context or {}).get("deployment"),
        "provider": (context or {}).get("provider") or "azure_openai",
        "routingTier": (context or {}).get("routingTier") or None,
        "promptTokens": prompt_tokens,
        "completionTokens": completion_tokens,
        "totalTokens": total_tokens or prompt_tokens + completion_tokens,
        "durationMs": round((time.perf_counter() - started_at) * 1000),
        "purpose": (context or {}).get("purpose") or "unknown",
    }
    model = payload["model"]
    if isinstance(model, str) and model:
        cost = cost_for_usage(
            CostTokenUsage(
                provider=str(payload["provider"]),
                model=model,
                deployment=str(payload["deployment"]) if payload["deployment"] else None,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
            )
        )
        payload["inputCostUsd"] = float(cost.input_cost_usd)
        payload["outputCostUsd"] = float(cost.output_cost_usd)
        payload["totalCostUsd"] = float(cost.total_cost_usd)
        payload["costPricingVersion"] = cost.pricing_version
        payload["costPricingMissing"] = cost.pricing_missing
        payload["normalizedProvider"] = cost.normalized_provider
        payload["normalizedModel"] = cost.normalized_model
        payload["costPricingSource"] = cost.pricing_source
    if failed:
        payload["failed"] = True
    return payload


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
