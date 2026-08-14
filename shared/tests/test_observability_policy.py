from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from shared.observability_policy import ObservabilityPolicy


class ObservabilityPolicyTests(unittest.TestCase):
    def test_unset_mode_preserves_legacy_provider_flags(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            policy = ObservabilityPolicy.from_environment()
        self.assertTrue(policy.allows_azure(True))
        self.assertTrue(policy.allows_langsmith(True))
        self.assertFalse(policy.allows_azure(False))

    def test_azure_mode_suppresses_langsmith(self) -> None:
        with patch.dict(os.environ, {"PEERLIV_OBSERVABILITY_MODE": "azure"}, clear=True):
            policy = ObservabilityPolicy.from_environment()
        self.assertTrue(policy.allows_azure(True))
        self.assertFalse(policy.allows_langsmith(True))

    def test_dual_mode_allows_both_requested_providers(self) -> None:
        with patch.dict(os.environ, {"PEERLIV_OBSERVABILITY_MODE": "dual"}, clear=True):
            policy = ObservabilityPolicy.from_environment()
        self.assertTrue(policy.allows_azure(True))
        self.assertTrue(policy.allows_langsmith(True))

    def test_disabled_mode_suppresses_both_providers(self) -> None:
        with patch.dict(os.environ, {"PEERLIV_OBSERVABILITY_MODE": "disabled"}, clear=True):
            policy = ObservabilityPolicy.from_environment()
        self.assertFalse(policy.allows_azure(True))
        self.assertFalse(policy.allows_langsmith(True))

    def test_rejects_unknown_mode(self) -> None:
        with patch.dict(os.environ, {"PEERLIV_OBSERVABILITY_MODE": "automatic"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Invalid PEERLIV_OBSERVABILITY_MODE"):
                ObservabilityPolicy.from_environment()


if __name__ == "__main__":
    unittest.main()
