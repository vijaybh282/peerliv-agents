"""Azure AI Content Safety Prompt Shields: a classifier for prompt-injection attacks.

``text:shieldPrompt`` takes a ``userPrompt`` (what a member typed) and up to five ``documents``
(third-party text a model will read, such as a post) and says, for each, whether it contains an
attack. It only reports; what to do with the answer is the caller's decision. Two things to keep in
mind when using it:

* "No attack" is not "safe". It is one layer next to fencing, output checks and the phrase rules.
* It is mainly trained on English, so text in other languages is less reliable.

The client never raises. A timeout, an HTTP error or a reply it cannot read comes back as a result
with ``error`` set and every verdict ``None`` ("could not decide"), so each caller chooses whether
to fail open (chat) or closed (approving a post).

Limits from the service: a prompt of up to 10,000 characters, and up to five documents totalling
10,000 characters. Longer text is cut, and extra documents are not sent.

Auth: an API key, or when no key is given an Entra ID token from ``DefaultAzureCredential`` (the
signed-in ``az`` user locally, the managed identity in Azure), which needs the Cognitive Services
User role on the resource.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx

logger = logging.getLogger(__name__)

API_VERSION = "2024-09-01"
MAX_PROMPT_CHARS = 10_000
MAX_DOCUMENTS = 5
MAX_DOCUMENT_CHARS_TOTAL = 10_000
_TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"
# The API requires a prompt even when only documents are checked.
_PLACEHOLDER_PROMPT = "Analyze the following documents."


@dataclass(frozen=True)
class ShieldResult:
    """What the service said. ``None`` means not asked, or could not be decided."""

    user_attack: bool | None = None
    document_attacks: list[bool | None] = field(default_factory=list)
    error: str | None = None
    latency_ms: int = 0

    @property
    def available(self) -> bool:
        return self.error is None

    @property
    def attack_detected(self) -> bool:
        return bool(self.user_attack) or any(self.document_attacks)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"available": self.available, "attack": self.attack_detected, "latencyMs": self.latency_ms}
        if self.error:
            data["error"] = self.error
        return data


class PromptShieldsClient:
    def __init__(
        self,
        endpoint: str,
        key: str = "",
        *,
        timeout: float = 3.0,
        api_version: str = API_VERSION,
        http: httpx.AsyncClient | None = None,
        credential: Any = None,
    ) -> None:
        self._endpoint = (endpoint or "").strip().rstrip("/")
        self._key = (key or "").strip()
        self._timeout = timeout
        self._api_version = api_version
        self._http = http
        self._credential = credential
        self._token: tuple[str, float] | None = None

    @property
    def configured(self) -> bool:
        return bool(self._endpoint)

    async def analyze(self, user_prompt: str | None = None, documents: Sequence[str] = ()) -> ShieldResult:
        """Check a member's message and/or documents. Never raises."""
        started = time.perf_counter()
        sent_documents = _documents_to_send(documents)
        if not self.configured:
            return ShieldResult(error="not_configured")
        if not (user_prompt or "").strip() and not sent_documents:
            return ShieldResult(error="nothing_to_check")

        body = {
            "userPrompt": (user_prompt or "").strip()[:MAX_PROMPT_CHARS] or _PLACEHOLDER_PROMPT,
            "documents": sent_documents,
        }
        try:
            headers = await self._headers()
            response = await self._post(body, headers)
            response.raise_for_status()
            data = response.json()
            result = _parse(data, asked_prompt=bool((user_prompt or "").strip()), document_count=len(sent_documents))
        except Exception as exc:  # the caller decides what an unavailable check means
            logger.warning("prompt_shields_failed error=%s", type(exc).__name__)
            return ShieldResult(error=type(exc).__name__, latency_ms=_elapsed(started))
        return ShieldResult(result[0], result[1], None, _elapsed(started))

    async def _post(self, body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        url = f"{self._endpoint}/contentsafety/text:shieldPrompt"
        params = {"api-version": self._api_version}
        if self._http is not None:
            return await self._http.post(url, params=params, json=body, headers=headers, timeout=self._timeout)
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await client.post(url, params=params, json=body, headers=headers)

    async def _headers(self) -> dict[str, str]:
        if self._key:
            return {"Ocp-Apim-Subscription-Key": self._key}
        return {"Authorization": f"Bearer {await self._bearer_token()}"}

    async def _bearer_token(self) -> str:
        if self._token and self._token[1] - time.time() > 120:
            return self._token[0]
        if self._credential is None:
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential()
        access = await asyncio.to_thread(self._credential.get_token, _TOKEN_SCOPE)
        self._token = (access.token, float(access.expires_on))
        return access.token


def _documents_to_send(documents: Sequence[str]) -> list[str]:
    """Up to five non-empty documents, cut so that together they fit the service's total."""
    texts = [text.strip() for text in documents or [] if text and text.strip()][:MAX_DOCUMENTS]
    if not texts:
        return []
    budget = MAX_DOCUMENT_CHARS_TOTAL // len(texts)
    return [text[:budget] for text in texts]


def _parse(data: Any, *, asked_prompt: bool, document_count: int) -> tuple[bool | None, list[bool | None]]:
    if not isinstance(data, dict):
        raise ValueError("unexpected reply")
    prompt = (data.get("userPromptAnalysis") or {}).get("attackDetected")
    analysed = data.get("documentsAnalysis") or []
    documents: list[bool | None] = [
        item.get("attackDetected") if isinstance(item, dict) and isinstance(item.get("attackDetected"), bool) else None
        for item in analysed[:document_count]
    ]
    documents += [None] * (document_count - len(documents))
    return (prompt if asked_prompt and isinstance(prompt, bool) else None), documents


def _elapsed(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
