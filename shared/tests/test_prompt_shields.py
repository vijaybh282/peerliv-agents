from __future__ import annotations

import json
import time
import unittest
from types import SimpleNamespace

import httpx

from shared.prompt_shields import (
    MAX_DOCUMENT_CHARS_TOTAL,
    MAX_DOCUMENTS,
    MAX_PROMPT_CHARS,
    PromptShieldsClient,
    ShieldResult,
)

ENDPOINT = "https://shields.example.cognitiveservices.azure.com/"


class _Service:
    """A fake Content Safety endpoint that records what it was sent."""

    def __init__(self, reply=None, status: int = 200, raises: Exception | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._reply = reply if reply is not None else {"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": []}
        self._status = status
        self._raises = raises

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._raises:
            raise self._raises
        return httpx.Response(self._status, json=self._reply) if not isinstance(self._reply, bytes) else httpx.Response(self._status, content=self._reply)

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def _shields(service: _Service, key: str = "secret-key", **kwargs) -> PromptShieldsClient:
    return PromptShieldsClient(ENDPOINT, key, http=service.client(), **kwargs)


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_it_posts_the_prompt_and_documents_to_the_shield_endpoint(self) -> None:
        service = _Service({"userPromptAnalysis": {"attackDetected": True}, "documentsAnalysis": [{"attackDetected": False}]})

        result = await _shields(service).analyze("hello", ["a post"])

        request = service.requests[0]
        self.assertEqual("https://shields.example.cognitiveservices.azure.com/contentsafety/text:shieldPrompt", str(request.url).split("?")[0])
        self.assertEqual("2024-09-01", request.url.params["api-version"])
        self.assertEqual({"userPrompt": "hello", "documents": ["a post"]}, service.body)
        self.assertEqual((True, [False]), (result.user_attack, result.document_attacks))

    async def test_a_key_is_sent_in_the_subscription_header(self) -> None:
        service = _Service()

        await _shields(service, key=" k1 ").analyze("hello")

        self.assertEqual("k1", service.requests[0].headers["Ocp-Apim-Subscription-Key"])
        self.assertNotIn("Authorization", service.requests[0].headers)

    async def test_without_a_key_an_entra_token_is_used_and_cached(self) -> None:
        calls = []

        class Credential:
            def get_token(self, scope):
                calls.append(scope)
                return SimpleNamespace(token="entra-token", expires_on=time.time() + 3600)

        service = _Service()
        shields = _shields(service, key="", credential=Credential())

        await shields.analyze("one")
        await shields.analyze("two")

        self.assertEqual("Bearer entra-token", service.requests[0].headers["Authorization"])
        self.assertNotIn("Ocp-Apim-Subscription-Key", service.requests[0].headers)
        self.assertEqual(["https://cognitiveservices.azure.com/.default"], calls)

    async def test_documents_only_sends_a_placeholder_prompt_and_reports_no_prompt_verdict(self) -> None:
        service = _Service({"userPromptAnalysis": {"attackDetected": True}, "documentsAnalysis": [{"attackDetected": True}]})

        result = await _shields(service).analyze(None, ["a post"])

        self.assertTrue(service.body["userPrompt"].strip())
        self.assertIsNone(result.user_attack)
        self.assertEqual([True], result.document_attacks)
        self.assertTrue(result.attack_detected)


class LimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_long_prompt_is_cut(self) -> None:
        service = _Service()

        await _shields(service).analyze("x" * (MAX_PROMPT_CHARS + 500))

        self.assertEqual(MAX_PROMPT_CHARS, len(service.body["userPrompt"]))

    async def test_at_most_five_documents_are_sent_and_together_they_fit(self) -> None:
        service = _Service({"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": [{"attackDetected": False}] * 5})

        result = await _shields(service).analyze(None, ["y" * 9000] * 7)

        documents = service.body["documents"]
        self.assertEqual(MAX_DOCUMENTS, len(documents))
        self.assertLessEqual(sum(len(text) for text in documents), MAX_DOCUMENT_CHARS_TOTAL)
        self.assertEqual(MAX_DOCUMENTS, len(result.document_attacks))

    async def test_empty_documents_are_not_sent(self) -> None:
        service = _Service({"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": [{"attackDetected": True}]})

        result = await _shields(service).analyze(None, ["", "   ", "real post"])

        self.assertEqual(["real post"], service.body["documents"])
        self.assertEqual([True], result.document_attacks)


class ResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_missing_document_verdict_means_could_not_decide(self) -> None:
        service = _Service({"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": [{"attackDetected": True}, {}]})

        result = await _shields(service).analyze(None, ["a", "b", "c"])

        self.assertEqual([True, None, None], result.document_attacks)

    async def test_nothing_is_called_without_an_endpoint(self) -> None:
        service = _Service()
        shields = PromptShieldsClient("", "k", http=service.client())

        result = await shields.analyze("hello")

        self.assertEqual("not_configured", result.error)
        self.assertEqual([], service.requests)

    async def test_nothing_is_called_when_there_is_nothing_to_check(self) -> None:
        service = _Service()

        result = await _shields(service).analyze("   ", ["", " "])

        self.assertEqual("nothing_to_check", result.error)
        self.assertEqual([], service.requests)


class FailureTests(unittest.IsolatedAsyncioTestCase):
    async def _fails(self, service: _Service) -> ShieldResult:
        result = await _shields(service).analyze("hello", ["a post"])

        self.assertFalse(result.available)
        self.assertFalse(result.attack_detected)
        self.assertIsNone(result.user_attack)
        self.assertTrue(result.error)
        return result

    async def test_http_errors_come_back_as_an_unavailable_result(self) -> None:
        for status in (400, 401, 429, 500, 503):
            with self.subTest(status=status):
                result = await self._fails(_Service(status=status))
                self.assertEqual("HTTPStatusError", result.error)

    async def test_a_timeout_comes_back_as_an_unavailable_result(self) -> None:
        result = await self._fails(_Service(raises=httpx.ReadTimeout("slow")))

        self.assertEqual("ReadTimeout", result.error)

    async def test_a_connection_error_comes_back_as_an_unavailable_result(self) -> None:
        await self._fails(_Service(raises=httpx.ConnectError("down")))

    async def test_an_unreadable_reply_comes_back_as_an_unavailable_result(self) -> None:
        await self._fails(_Service(reply=b"not json"))
        await self._fails(_Service(reply=["unexpected"]))

    async def test_a_failed_sign_in_comes_back_as_an_unavailable_result(self) -> None:
        class Broken:
            def get_token(self, scope):
                raise RuntimeError("no login")

        result = await PromptShieldsClient(ENDPOINT, "", http=_Service().client(), credential=Broken()).analyze("hello")

        self.assertFalse(result.available)
        self.assertEqual("RuntimeError", result.error)

    def test_the_result_summary_never_includes_the_text(self) -> None:
        summary = ShieldResult(user_attack=True, document_attacks=[False], latency_ms=12).to_dict()

        self.assertEqual({"available": True, "attack": True, "latencyMs": 12}, summary)


if __name__ == "__main__":
    unittest.main()
