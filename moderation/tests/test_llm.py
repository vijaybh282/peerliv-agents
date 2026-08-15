import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.llm import _generate_json_azure


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeAzureChatOpenAI:
    instances = []

    def __init__(self, **kwargs) -> None:
        self.options = kwargs
        self.__class__.instances.append(self)

    async def ainvoke(self, _messages):
        return SimpleNamespace(
            content=json.dumps({"decision": "approve", "confidence": 0.93})
        )


class Gpt5MiniTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_gpt5_mini_with_json_mode(self) -> None:
        messages_module = SimpleNamespace(
            HumanMessage=_Message,
            SystemMessage=_Message,
        )
        openai_module = SimpleNamespace(AzureChatOpenAI=_FakeAzureChatOpenAI)

        with (
            patch.dict(
                sys.modules,
                {
                    "langchain_core.messages": messages_module,
                    "langchain_openai": openai_module,
                },
            ),
            patch("app.services.llm.settings.azure_openai_endpoint", "https://example.openai.azure.com"),
            patch("app.services.llm.settings.azure_openai_api_key", "test-key"),
            patch("app.services.llm.settings.azure_openai_api_version", "2024-10-21"),
        ):
            result = await _generate_json_azure(
                system_prompt="Return JSON.",
                user_prompt="Review this post.",
                max_tokens=300,
                temperature=0.0,
                deployment="gpt-5-mini",
            )

        client = _FakeAzureChatOpenAI.instances[-1]
        self.assertEqual(client.options["azure_deployment"], "gpt-5-mini")
        self.assertEqual(client.options["api_version"], "2024-10-21")
        self.assertEqual(client.options["max_completion_tokens"], 300)
        self.assertNotIn("max_tokens", client.options)
        self.assertNotIn("temperature", client.options)
        self.assertEqual(
            client.options["model_kwargs"]["response_format"]["type"],
            "json_object",
        )
        self.assertEqual(result["decision"], "approve")


if __name__ == "__main__":
    unittest.main()
