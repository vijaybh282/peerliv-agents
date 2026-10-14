from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import shared.observability as observability


class AzureObservabilitySettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        observability._CONFIGURED = False

    def test_defaults_production_sampling_to_five_percent(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "prod"}, clear=True):
            settings = observability.AzureObservabilitySettings.from_environment("service")

        self.assertEqual(0.05, settings.sampling_ratio)
        self.assertFalse(settings.capture_content)

    def test_rejects_content_capture_in_production(self) -> None:
        with patch.dict(
            os.environ,
            {"APP_ENV": "prod", "PEERLIV_TRACE_CONTENT_ENABLED": "true"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "prohibited"):
                observability.AzureObservabilitySettings.from_environment("service")

    def test_disabled_configuration_does_not_import_or_initialize_sdk(self) -> None:
        calls: list[dict] = []
        with patch.dict(os.environ, {"AZURE_OBSERVABILITY_ENABLED": "false"}, clear=True):
            result = observability.configure_azure_observability(
                "service", initializer=lambda **kwargs: calls.append(kwargs)
            )

        self.assertFalse(result.configured)
        self.assertEqual("disabled", result.reason)
        self.assertEqual([], calls)

    def test_langsmith_mode_suppresses_azure_even_when_requested(self) -> None:
        environment = {
            "PEERLIV_OBSERVABILITY_MODE": "langsmith",
            "AZURE_OBSERVABILITY_ENABLED": "true",
            "APPLICATIONINSIGHTS_CONNECTION_STRING": "test-connection",
        }
        with patch.dict(os.environ, environment, clear=True):
            settings = observability.AzureObservabilitySettings.from_environment("service")

        self.assertFalse(settings.enabled)

    def test_enabled_configuration_requires_connection_string(self) -> None:
        with patch.dict(
            os.environ,
            {"AZURE_OBSERVABILITY_ENABLED": "true"},
            clear=True,
        ):
            result = observability.configure_azure_observability("service")

        self.assertFalse(result.configured)
        self.assertEqual("missing_connection_string", result.reason)

    def test_configures_privacy_safe_microsoft_distro(self) -> None:
        calls: list[dict] = []
        environment = {
            "APP_ENV": "dev",
            "AZURE_OBSERVABILITY_ENABLED": "true",
            "APPLICATIONINSIGHTS_CONNECTION_STRING": "test-connection",
            "PEERLIV_TRACE_SAMPLE_RATE": "0.25",
            "PEERLIV_TRACE_CONTENT_ENABLED": "false",
        }
        with patch.dict(os.environ, environment, clear=True):
            result = observability.configure_azure_observability(
                "peerliv-test", initializer=lambda **kwargs: calls.append(kwargs)
            )
            resource_attributes = os.environ["OTEL_RESOURCE_ATTRIBUTES"]

        self.assertTrue(result.configured)
        self.assertEqual(0.25, result.sampling_ratio)
        self.assertEqual(1, len(calls))
        self.assertTrue(calls[0]["enable_azure_monitor"])
        self.assertFalse(calls[0]["enable_sensitive_data"])
        self.assertTrue(calls[0]["disable_logging"])
        self.assertTrue(calls[0]["instrumentation_options"]["langchain"]["enabled"])
        self.assertNotIn("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", os.environ)
        self.assertIn("service.namespace=peerliv", resource_attributes)
        self.assertIn(
            "deployment.environment.name=dev",
            resource_attributes,
        )

    def test_configuration_is_idempotent_within_a_process(self) -> None:
        calls: list[dict] = []
        environment = {
            "AZURE_OBSERVABILITY_ENABLED": "true",
            "APPLICATIONINSIGHTS_CONNECTION_STRING": "test-connection",
        }
        with patch.dict(os.environ, environment, clear=True):
            first = observability.configure_azure_observability(
                "service", initializer=lambda **kwargs: calls.append(kwargs)
            )
            second = observability.configure_azure_observability(
                "service", initializer=lambda **kwargs: calls.append(kwargs)
            )

        self.assertEqual("configured", first.reason)
        self.assertEqual("already_configured", second.reason)
        self.assertEqual(1, len(calls))


class RedactionTests(unittest.TestCase):
    def test_drops_non_allowlisted_attributes(self) -> None:
        safe = observability.safe_span_attributes(
            {
                "peerliv.status": "success",
                "user.email": "patient@example.com",
                "gen_ai.prompt": "private prompt",
                "authorization": "Bearer secret",
            }
        )

        self.assertEqual({"peerliv.status": "success"}, safe)

    def test_redacts_sensitive_values_and_bounds_length(self) -> None:
        value = "contact patient@example.com with Bearer abc.def.ghi " + ("x" * 400)
        safe = observability.safe_span_attributes({"peerliv.error.category": value})

        self.assertNotIn("patient@example.com", safe["peerliv.error.category"])
        self.assertNotIn("Bearer abc.def.ghi", safe["peerliv.error.category"])
        self.assertLessEqual(len(safe["peerliv.error.category"]), 256)

    def test_keeps_numeric_token_counts(self) -> None:
        safe = observability.safe_span_attributes(
            {
                "gen_ai.usage.input_tokens": 12,
                "gen_ai.usage.output_tokens": 7,
                "gen_ai.usage.total_tokens": 19,
            }
        )

        self.assertEqual(19, safe["gen_ai.usage.total_tokens"])


class FlushTests(unittest.TestCase):
    def test_flushes_short_lived_provider(self) -> None:
        provider = unittest.mock.Mock()
        provider.force_flush.return_value = True
        self.assertTrue(observability.flush_azure_observability(1234, provider=provider))
        provider.force_flush.assert_called_once_with(timeout_millis=1234)


if __name__ == "__main__":
    unittest.main()
