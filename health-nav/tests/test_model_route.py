from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from app.config import settings
from app.services.model_route import health_nav_route


class HealthNavRouteTests(unittest.TestCase):
    def test_the_configured_chat_deployment_is_used_when_the_mini_one_is_not_set(self) -> None:
        with (
            patch.dict(os.environ, {"AZURE_OPENAI_MINI_DEPLOYMENT": ""}),
            patch.object(settings, "azure_openai_deployment", "peerliv-chat"),
        ):
            route = health_nav_route("classify_intent")

        self.assertEqual("peerliv-chat", route.deployment)

    def test_the_mini_deployment_is_still_preferred_when_set(self) -> None:
        with (
            patch.dict(os.environ, {"AZURE_OPENAI_MINI_DEPLOYMENT": "my-mini"}),
            patch.object(settings, "azure_openai_deployment", "peerliv-chat"),
        ):
            self.assertEqual("my-mini", health_nav_route("classify_intent").deployment)

    def test_every_health_nav_step_gets_a_usable_deployment(self) -> None:
        steps = (
            "classify_intent",
            "generate_dual_section",
            "appointment_classify_prep",
            "appointment_plain_language",
            "appointment_suggest_questions",
        )
        with (
            patch.dict(os.environ, {"AZURE_OPENAI_MINI_DEPLOYMENT": "", "AZURE_OPENAI_DEPLOYMENT": ""}),
            patch.object(settings, "azure_openai_deployment", "peerliv-chat"),
        ):
            for step in steps:
                with self.subTest(step=step):
                    self.assertEqual("peerliv-chat", health_nav_route(step).deployment)

    def test_nothing_configured_falls_back_to_the_model_name(self) -> None:
        with (
            patch.dict(os.environ, {"AZURE_OPENAI_MINI_DEPLOYMENT": ""}),
            patch.object(settings, "azure_openai_deployment", ""),
        ):
            self.assertEqual("gpt-4o-mini", health_nav_route("classify_intent").deployment)


if __name__ == "__main__":
    unittest.main()
