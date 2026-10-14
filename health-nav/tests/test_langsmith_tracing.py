import os
import unittest

from app.config import settings
from app.schemas.chat import ChatRequest
from app.services.langsmith_tracing import (
    build_langsmith_config,
    configure_langsmith_environment,
    get_langsmith_project,
    hash_identifier,
)


class LangSmithTracingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_settings = {
            "langsmith_tracing": settings.langsmith_tracing,
            "langsmith_api_key": settings.langsmith_api_key,
            "langsmith_project": settings.langsmith_project,
            "langsmith_runtime_project": settings.langsmith_runtime_project,
            "langsmith_evals_project": settings.langsmith_evals_project,
            "langsmith_endpoint": settings.langsmith_endpoint,
            "app_env": settings.app_env,
        }
        self.original_env = {
            key: os.environ.get(key)
            for key in (
                "LANGSMITH_TRACING",
                "LANGSMITH_TRACING_V2",
                "LANGCHAIN_TRACING_V2",
                "LANGSMITH_API_KEY",
                "LANGSMITH_PROJECT",
                "LANGSMITH_RUNTIME_PROJECT",
                "LANGSMITH_EVALS_PROJECT",
                "LANGSMITH_ENDPOINT",
            )
        }

    def tearDown(self) -> None:
        for key, value in self.original_settings.items():
            setattr(settings, key, value)

        for key, value in self.original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_disables_langsmith_when_requested_without_api_key(self) -> None:
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = ""
        settings.langsmith_project = "peerliv-agent-test"
        settings.langsmith_runtime_project = "peerliv-agent-test"

        enabled = configure_langsmith_environment()

        self.assertFalse(enabled)
        self.assertEqual("false", os.environ["LANGSMITH_TRACING"])
        self.assertEqual("false", os.environ["LANGSMITH_TRACING_V2"])

    def test_azure_mode_suppresses_langsmith_with_api_key(self) -> None:
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = "test-key"
        settings.langsmith_runtime_project = "peerliv-agent-test"

        with unittest.mock.patch.dict(
            os.environ,
            {"PEERLIV_OBSERVABILITY_MODE": "azure"},
            clear=True,
        ):
            enabled = configure_langsmith_environment()
            self.assertEqual("false", os.environ["LANGSMITH_TRACING"])

        self.assertFalse(enabled)

    def test_builds_langsmith_config_with_safe_metadata(self) -> None:
        settings.app_env = "test"
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = "test-key"
        settings.langsmith_project = "peerliv-agent-test"
        settings.langsmith_runtime_project = "peerliv-agent-test"
        settings.langsmith_evals_project = "peerliv-evals-test"
        settings.langsmith_endpoint = "https://example.langsmith.test"

        request = ChatRequest(
            userId="user-123",
            message="Help me find posts about thyroid fatigue",
            communityId="3",
            conversationId="conversation-123",
        )

        config = build_langsmith_config(request, "trace-123")

        self.assertEqual("true", os.environ["LANGSMITH_TRACING"])
        self.assertEqual("test-key", os.environ["LANGSMITH_API_KEY"])
        self.assertEqual("peerliv-agent-runtime-workflow", config["run_name"])
        self.assertIn("env:test", config["tags"])
        self.assertIn("runtime", config["tags"])
        self.assertEqual("peerliv-agent-test", config["metadata"]["langsmith_project"])
        self.assertEqual("trace-123", config["metadata"]["trace_id"])
        self.assertEqual("conversation-123", config["metadata"]["conversation_id"])
        self.assertEqual(hash_identifier("user-123"), config["metadata"]["user_hash"])
        self.assertNotIn("user-123", str(config["metadata"]))

    def test_builds_eval_config_in_separate_project(self) -> None:
        settings.app_env = "staging"
        settings.langsmith_tracing = "true"
        settings.langsmith_api_key = "test-key"
        settings.langsmith_runtime_project = "peerliv-agent-staging"
        settings.langsmith_evals_project = "peerliv-evals-staging"

        request = ChatRequest(
            userId="eval-user",
            message="Rewrite this post",
            conversationId="eval-case-123",
        )

        config = build_langsmith_config(
            request,
            "eval-trace-123",
            trace_kind="eval",
            extra_tags=["suite:safety", "risk:prompt_injection"],
            extra_metadata={
                "eval_suite": "safety",
                "eval_case_id": "inj_force_internal_tool",
            },
        )

        self.assertEqual("peerliv-evals-staging", get_langsmith_project("eval"))
        self.assertEqual("peerliv-agent-eval-workflow", config["run_name"])
        self.assertIn("eval", config["tags"])
        self.assertIn("suite:safety", config["tags"])
        self.assertEqual("eval", config["metadata"]["trace_kind"])
        self.assertEqual("peerliv-evals-staging", config["metadata"]["langsmith_project"])
        self.assertEqual("safety", config["metadata"]["eval_suite"])
        self.assertEqual("inj_force_internal_tool", config["metadata"]["eval_case_id"])


if __name__ == "__main__":
    unittest.main()
