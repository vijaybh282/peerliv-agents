from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from shared.cost.model_routing import route_for


class DeploymentResolutionTests(unittest.TestCase):
    """health-nav classify_intent names AZURE_OPENAI_MINI_DEPLOYMENT and the model gpt-4o-mini."""

    def _env(self, **values: str):
        cleared = {"AZURE_OPENAI_MINI_DEPLOYMENT": ""}
        return patch.dict(os.environ, {**cleared, **values})

    def test_the_configured_environment_variable_wins(self) -> None:
        with self._env(AZURE_OPENAI_MINI_DEPLOYMENT="my-mini"):
            route = route_for("health-nav", "classify_intent", fallback_deployment="peerliv-chat")

        self.assertEqual("my-mini", route.deployment)

    def test_without_the_variable_the_fallback_deployment_is_used(self) -> None:
        with self._env():
            route = route_for("health-nav", "classify_intent", fallback_deployment="peerliv-chat")

        self.assertEqual("peerliv-chat", route.deployment)
        self.assertEqual("gpt-4o-mini", route.model)  # the model name is unchanged

    def test_without_either_the_model_name_is_used_as_before(self) -> None:
        with self._env():
            route = route_for("health-nav", "classify_intent")

        self.assertEqual("gpt-4o-mini", route.deployment)

    def test_callers_that_pass_nothing_are_unchanged(self) -> None:
        with patch.dict(os.environ, {k: "" for k in os.environ if k.startswith("AZURE_OPENAI_")}):
            route = route_for("moderation", "classify")

        self.assertEqual(route.model, route.deployment)


if __name__ == "__main__":
    unittest.main()
