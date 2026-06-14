import sys
import types
import unittest

from app.services import llm
from app.services.llm import clear_embedding_llm_cache
from app.services.token_usage import (
    TokenUsageCallback,
    reset_current_token_collector,
    set_current_token_collector,
)


class _FakeAzureChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeAzureOpenAIEmbeddings:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class LlmFactoryTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_embedding_llm_cache()
        self.original_module = sys.modules.get("langchain_openai")
        fake_module = types.SimpleNamespace(
            AzureChatOpenAI=_FakeAzureChatOpenAI,
            AzureOpenAIEmbeddings=_FakeAzureOpenAIEmbeddings,
        )
        sys.modules["langchain_openai"] = fake_module

    def tearDown(self) -> None:
        if self.original_module is None:
            sys.modules.pop("langchain_openai", None)
        else:
            sys.modules["langchain_openai"] = self.original_module

    def test_chat_llm_uses_retry_timeout_and_temperature(self):
        collector = TokenUsageCallback()
        token = set_current_token_collector(collector)
        try:
            client = llm.get_llm(temperature=0.4)
        finally:
            reset_current_token_collector(token)

        self.assertEqual(3, client.kwargs["max_retries"])
        self.assertEqual(30.0, client.kwargs["request_timeout"])
        self.assertEqual(0.4, client.kwargs["temperature"])
        self.assertEqual([collector], client.kwargs["callbacks"])

    def test_embedding_llm_uses_central_retry_timeout_config(self):
        client = llm.get_embedding_llm()

        self.assertEqual(3, client.kwargs["max_retries"])
        self.assertEqual(30.0, client.kwargs["request_timeout"])
        self.assertEqual(client.kwargs["azure_deployment"], llm.settings.azure_openai_embedding_deployment)

    def test_embedding_llm_is_reused(self):
        first = llm.get_embedding_llm()
        second = llm.get_embedding_llm()

        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
