import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def _azure_openai_v1_base_url(endpoint: str) -> str:
    """Return an OpenAI v1 base URL for resource or project endpoints."""
    normalized = endpoint.strip().rstrip("/")
    if normalized.endswith("/openai/v1"):
        return f"{normalized}/"
    return f"{normalized}/openai/v1/"


def _strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _extract_json_text(text: str) -> str:
    cleaned = _strip_code_fences(text)
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)

    depth = 0
    in_string = False
    escape = False

    for index in range(start, len(cleaned)):
        char = cleaned[index]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : index + 1]
                json.loads(candidate)
                return candidate

    raise json.JSONDecodeError("Unterminated JSON object", cleaned, start)


async def generate_json(
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 800,
    temperature: float = 0.0,
    provider: str = "azure_openai",
    model: str | None = None,
    deployment: str | None = None,
) -> dict[str, Any]:
    if provider == "azure_openai":
        try:
            return await _generate_json_azure(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                deployment=deployment or settings.azure_openai_deployment,
            )
        except Exception as exc:
            logger.warning(
                "Azure OpenAI request failed: %s",
                exc,
            )

    raise RuntimeError("No LLM configuration available for moderation agent")


async def _generate_json_azure(
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    deployment: str,
) -> dict[str, Any]:
    if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
        raise RuntimeError("Azure OpenAI is not configured")

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=settings.azure_openai_api_key,
        base_url=_azure_openai_v1_base_url(settings.azure_openai_endpoint),
        max_retries=2,
        timeout=settings.request_timeout_seconds,
    )

    request_options: dict[str, Any] = {
        "model": deployment,
        "instructions": system_prompt,
        "input": user_prompt,
        "max_output_tokens": max_tokens,
        "text": {"format": {"type": "json_object"}},
    }

    # GPT-5 reasoning models do not accept custom temperature values.
    if not deployment.lower().startswith("gpt-5"):
        request_options["temperature"] = temperature

    response = await client.responses.create(
        **request_options,
    )
    return json.loads(_extract_json_text(response.output_text))
