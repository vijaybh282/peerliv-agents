from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schemas import TokenUsage


@dataclass(frozen=True)
class ExtractedRunUsage:
    run_id: str
    provider: str
    model: str
    deployment: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    missing_usage: bool = False


def extract_run_usage(run: Any) -> ExtractedRunUsage:
    provider = str(_find_first(run, ("provider", "ls_provider", "model_provider")) or "azure_openai")
    model = str(
        _find_first(
            run,
            (
                "ls_model_name",
                "model",
                "model_name",
                "modelName",
            ),
        )
        or _find_first(
            run,
            (
                "deployment",
                "azure_deployment",
                "azureDeployment",
                "deployment_name",
                "deploymentName",
            ),
        )
        or _model_from_tags(run)
        or ""
    )
    deployment = (
        _find_first(
            run,
            (
                "deployment",
                "azure_deployment",
                "azureDeployment",
                "deployment_name",
                "deploymentName",
            ),
        )
        or _deployment_from_tags(run)
    )
    input_tokens = _int(_find_first(run, (
        "prompt_tokens",
        "input_tokens",
        "inputTokens",
        "promptTokens",
        "total_input_tokens",
    )))
    output_tokens = _int(_find_first(run, (
        "completion_tokens",
        "output_tokens",
        "outputTokens",
        "completionTokens",
        "total_output_tokens",
    )))
    total_tokens = _int(_find_first(run, ("total_tokens", "totalTokens", "totalTokensCount")))
    if not total_tokens:
        total_tokens = input_tokens + output_tokens

    return ExtractedRunUsage(
        run_id=str(getattr(run, "id", "") or _dict_get(run, "id") or ""),
        provider=provider,
        model=model,
        deployment=str(deployment) if deployment else None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        missing_usage=input_tokens == 0 and output_tokens == 0,
    )


def extract_run_usages(run: Any) -> list[ExtractedRunUsage]:
    llm_calls = _find_llm_calls(run)
    if llm_calls:
        usages: list[ExtractedRunUsage] = []
        run_id = str(getattr(run, "id", "") or _dict_get(run, "id") or "")
        for index, call in enumerate(llm_calls):
            if not isinstance(call, dict):
                continue
            usage = extract_run_usage({"id": f"{run_id}:llm:{index}", "metadata": call})
            if not usage.missing_usage or usage.model or usage.deployment:
                usages.append(usage)
        return usages

    return [extract_run_usage(run)]


def token_usage_from_run(run: Any) -> TokenUsage:
    extracted = extract_run_usage(run)
    return TokenUsage(
        provider=extracted.provider,
        model=extracted.model,
        deployment=extracted.deployment,
        input_tokens=extracted.input_tokens,
        output_tokens=extracted.output_tokens,
    )


def _find_first(value: Any, keys: tuple[str, ...]) -> Any:
    candidates = [
        getattr(value, "usage_metadata", None),
        _nested_get(getattr(value, "extra", None), ("metadata",)),
        getattr(value, "metadata", None),
        _nested_get(getattr(value, "outputs", None), ("usage_metadata",)),
        _nested_get(_dict_get(value, "outputs"), ("usage_metadata",)),
        _nested_get(getattr(value, "extra", None), ("invocation_params",)),
        getattr(value, "inputs", None),
        getattr(value, "outputs", None),
        getattr(value, "extra", None),
        getattr(value, "events", None),
        getattr(value, "serialized", None),
        getattr(value, "config", None),
        _dict_get(value, "usage_metadata"),
        _nested_get(_dict_get(value, "extra"), ("metadata",)),
        _dict_get(value, "metadata"),
        _nested_get(_dict_get(value, "extra"), ("invocation_params",)),
        _dict_get(value, "inputs"),
        _dict_get(value, "outputs"),
        _dict_get(value, "extra"),
        _dict_get(value, "events"),
        _dict_get(value, "serialized"),
        _dict_get(value, "config"),
        value,
    ]
    for candidate in candidates:
        found = _walk(candidate, keys)
        if found is not None:
            return found
    return None


def _find_llm_calls(run: Any) -> list[Any]:
    value = _find_first(run, ("llmCalls", "llm_calls"))
    return value if isinstance(value, list) else []


def _walk(value: Any, keys: tuple[str, ...]) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in keys:
            if key in value:
                return value[key]
        for child in value.values():
            found = _walk(child, keys)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _walk(child, keys)
            if found is not None:
                return found
    else:
        for key in keys:
            if hasattr(value, key):
                return getattr(value, key)
    return None


def _dict_get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


def _nested_get(value: Any, keys: tuple[str, ...]) -> Any:
    current = value
    for key in keys:
        if current is None:
            return None
        current = _dict_get(current, key) if isinstance(current, dict) else getattr(current, key, None)
    return current


def _model_from_tags(run: Any) -> str | None:
    return _tag_value(run, ("model", "model_name", "ls_model_name"))


def _deployment_from_tags(run: Any) -> str | None:
    return _tag_value(run, ("deployment", "azure_deployment", "deployment_name"))


def _tag_value(run: Any, keys: tuple[str, ...]) -> str | None:
    tags = getattr(run, "tags", None) or _dict_get(run, "tags")
    if not isinstance(tags, (list, tuple, set)):
        return None
    prefixes = tuple(f"{key}:" for key in keys) + tuple(f"{key}=" for key in keys)
    for tag in tags:
        text = str(tag).strip()
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix):
                return text[len(prefix):].strip()
    return None


def _int(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0
