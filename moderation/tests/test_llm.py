import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.llm import _azure_openai_v1_base_url, _generate_json_azure


class _FakeResponses:
    def __init__(self) -> None:
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            output_text=json.dumps({"decision": "approve", "confidence": 0.93})
        )


class _FakeAsyncOpenAI:
    instances = []

    def __init__(self, **kwargs) -> None:
        self.options = kwargs
        self.responses = _FakeResponses()
        self.__class__.instances.append(self)


class Gpt5MiniTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_gpt5_mini_with_v1_responses_json_mode(self) -> None:
        with (
            patch.dict(
                sys.modules,
                {"openai": SimpleNamespace(AsyncOpenAI=_FakeAsyncOpenAI)},
            ),
            patch("app.services.llm.settings.azure_openai_endpoint", "https://example.openai.azure.com"),
            patch("app.services.llm.settings.azure_openai_api_key", "test-key"),
        ):
            result = await _generate_json_azure(
                system_prompt="Return JSON.",
                user_prompt="Review this post.",
                max_tokens=300,
                temperature=0.0,
                deployment="gpt-5-mini",
            )

        client = _FakeAsyncOpenAI.instances[-1]
        request = client.responses.requests[-1]
        self.assertEqual(client.options["base_url"], "https://example.openai.azure.com/openai/v1/")
        self.assertEqual(client.options["api_key"], "test-key")
        self.assertEqual(request["model"], "gpt-5-mini")
        self.assertEqual(request["instructions"], "Return JSON.")
        self.assertEqual(request["input"], "Review this post.")
        self.assertEqual(request["max_output_tokens"], 300)
        self.assertNotIn("temperature", request)
        self.assertEqual(
            request["text"]["format"]["type"],
            "json_object",
        )
        self.assertEqual(result["decision"], "approve")

    async def test_non_gpt5_model_keeps_temperature(self) -> None:
        with (
            patch.dict(
                sys.modules,
                {"openai": SimpleNamespace(AsyncOpenAI=_FakeAsyncOpenAI)},
            ),
            patch("app.services.llm.settings.azure_openai_endpoint", "https://example.openai.azure.com/openai/v1/"),
            patch("app.services.llm.settings.azure_openai_api_key", "test-key"),
        ):
            await _generate_json_azure(
                system_prompt="Return JSON.",
                user_prompt="Review this post.",
                max_tokens=300,
                temperature=0.2,
                deployment="gpt-4.1-mini",
            )

        request = _FakeAsyncOpenAI.instances[-1].responses.requests[-1]
        self.assertEqual(request["temperature"], 0.2)

    def test_preserves_existing_v1_base_url(self) -> None:
        self.assertEqual(
            _azure_openai_v1_base_url("https://example.openai.azure.com/openai/v1/"),
            "https://example.openai.azure.com/openai/v1/",
        )


if __name__ == "__main__":
    unittest.main()
