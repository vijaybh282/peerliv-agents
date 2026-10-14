from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache

from app.config import settings


@dataclass(frozen=True)
class ContentSafetyResult:
    severities: dict[str, int]
    blocklist_match: bool = False


@lru_cache(maxsize=1)
def _content_safety_client():
    endpoint = settings.azure_content_safety_endpoint.strip()
    if not endpoint:
        raise RuntimeError("Azure Content Safety endpoint is not configured")

    from azure.ai.contentsafety import ContentSafetyClient

    if settings.azure_content_safety_key:
        from azure.core.credentials import AzureKeyCredential

        credential = AzureKeyCredential(settings.azure_content_safety_key)
    else:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()

    return ContentSafetyClient(endpoint=endpoint, credential=credential)


async def analyze_text(text: str) -> ContentSafetyResult:
    from azure.ai.contentsafety.models import AnalyzeTextOptions, TextCategory

    request = AnalyzeTextOptions(
        text=(text or "")[:10_000],
        categories=[
            TextCategory.HATE,
            TextCategory.SELF_HARM,
            TextCategory.SEXUAL,
            TextCategory.VIOLENCE,
        ],
    )
    response = await asyncio.to_thread(_content_safety_client().analyze_text, request)
    severities: dict[str, int] = {}
    for item in response.categories_analysis or []:
        raw_category = getattr(item.category, "value", item.category)
        category = str(raw_category).split(".")[-1].replace("_", "").lower()
        severities[category] = int(item.severity or 0)
    return ContentSafetyResult(
        severities=severities,
        blocklist_match=bool(response.blocklists_match),
    )
