import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def _extract_text_from_anthropic(response: Any) -> str:
    chunks: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            chunks.append(text)
    return "".join(chunks).strip()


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
                "Azure OpenAI request failed; attempting Claude fallback if configured: %s",
                exc,
            )

    if settings.anthropic_api_key and settings.fallback_to_direct_claude:
        try:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=settings.anthropic_api_key)
            response = await client.messages.create(
                model=model or settings.anthropic_model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return json.loads(_extract_json_text(_extract_text_from_anthropic(response)))
        except Exception as exc:
            logger.warning(
                "Anthropic request failed: %s",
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

    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import AzureChatOpenAI

    llm = AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=deployment,
        temperature=temperature,
        max_retries=2,
        request_timeout=settings.request_timeout_seconds,
        max_tokens=max_tokens,
    )
    response = await llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return json.loads(_extract_json_text(
        response.content if isinstance(response.content, str) else str(response.content)
    ))
