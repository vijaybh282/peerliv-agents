import os
import unittest

from app.config import settings
from app.services.langsmith_tracing import (
    configure_langsmith_environment,
    hash_identifier,
    safe_trace_fields,
)


class LangSmithTracingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_settings = {
            "langsmith_tracing": settings.langsmith_tracing,
            "langsmith_api_key": settings.langsmith_api_key,
            "langsmith_project": settings.langsmith_project,
            "langsmith_endpoint": settings.langsmith_endpoint,
        }
        self.original_env = {
            key: os.environ.get(key)
            for key in [
                "LANGSMITH_TRACING",
                "LANGSMITH_TRACING_V2",
                "LANGCHAIN_TRACING_V2",
                "LANGSMITH_API_KEY",
                "LANGCHAIN_API_KEY",
                "LANGSMITH_PROJECT",
                "LANGCHAIN_PROJECT",
                "LANGSMITH_ENDPOINT",
                "LANGCHAIN_ENDPOINT",
            ]
        }

    def tearDown(self) -> None:
        for key, value in self.original_settings.items():
            setattr(settings, key, value)
        for key, value in self.original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_disables_tracing_when_api_key_missing(self) -> None:
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = ""
        settings.langsmith_project = "peerliv-mcp-server-test"

        enabled = configure_langsmith_environment(settings)

        self.assertFalse(enabled)
        self.assertEqual("false", os.environ["LANGSMITH_TRACING"])
        self.assertEqual("false", os.environ["LANGSMITH_TRACING_V2"])
        self.assertEqual("false", os.environ["LANGCHAIN_TRACING_V2"])

    def test_configures_langsmith_and_langchain_aliases(self) -> None:
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = "test-key"
        settings.langsmith_project = "peerliv-mcp-server-test"
        settings.langsmith_endpoint = "https://example.langsmith.test"

        enabled = configure_langsmith_environment(settings)

        self.assertTrue(enabled)
        self.assertEqual("true", os.environ["LANGSMITH_TRACING"])
        self.assertEqual("true", os.environ["LANGSMITH_TRACING_V2"])
        self.assertEqual("true", os.environ["LANGCHAIN_TRACING_V2"])
        self.assertEqual("test-key", os.environ["LANGSMITH_API_KEY"])
        self.assertEqual("test-key", os.environ["LANGCHAIN_API_KEY"])
        self.assertEqual("peerliv-mcp-server-test", os.environ["LANGSMITH_PROJECT"])
        self.assertEqual("peerliv-mcp-server-test", os.environ["LANGCHAIN_PROJECT"])
        self.assertEqual("https://example.langsmith.test", os.environ["LANGSMITH_ENDPOINT"])
        self.assertEqual("https://example.langsmith.test", os.environ["LANGCHAIN_ENDPOINT"])

    def test_safe_trace_fields_hashes_user_and_summarizes_text(self) -> None:
        fields = safe_trace_fields(
            caller="engagement-agent",
            user_id=123,
            query="metformin side effects",
            community_id="pcos",
        )

        self.assertEqual("peerliv-mcp-server", fields["service"])
        self.assertEqual("engagement-agent", fields["caller"])
        self.assertEqual(hash_identifier(123), fields["user_hash"])
        self.assertEqual(22, fields["query_length"])
        self.assertNotIn("metformin side effects", fields.values())


if __name__ == "__main__":
    unittest.main()
