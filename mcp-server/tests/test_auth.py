import unittest
from unittest.mock import patch

from app import auth


class McpAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_token_map = auth._TOKEN_MAP.copy()
        auth._TOKEN_MAP = {
            "health-token": "health-nav-agent",
            "moderation-token": "moderation-agent",
            "engagement-token": "engagement-agent",
        }

    def tearDown(self) -> None:
        auth._TOKEN_MAP = self.original_token_map

    def test_require_caller_accepts_allowed_agent(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "moderation-token"},
        ):
            caller = auth.require_caller(None, allowed=["moderation-agent"])

        self.assertEqual("moderation-agent", caller)

    def test_require_caller_blocks_wrong_agent(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "health-token"},
        ):
            with self.assertRaises(PermissionError):
                auth.require_caller(None, allowed=["moderation-agent"])

    def test_require_caller_blocks_missing_token(self):
        with patch("app.auth.get_http_headers", return_value={}):
            with self.assertRaises(PermissionError):
                auth.require_caller(None, allowed=["moderation-agent"])

    def test_tool_policy_blocks_moderation_from_search_posts(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "moderation-token"},
        ):
            with self.assertRaises(PermissionError):
                auth.require_tool_caller(None, "search_community_posts")

    def test_tool_policy_allows_moderation_author_context(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "moderation-token"},
        ):
            caller = auth.require_tool_caller(None, "get_author_context")

        self.assertEqual("moderation-agent", caller)

    def test_tool_policy_blocks_health_nav_from_author_context(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "health-token"},
        ):
            with self.assertRaises(PermissionError):
                auth.require_tool_caller(None, "get_author_context")

    def test_tool_policy_allows_engagement_search_posts(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "engagement-token"},
        ):
            caller = auth.require_tool_caller(None, "search_community_posts")

        self.assertEqual("engagement-agent", caller)

    def test_tool_policy_requires_registered_tool_policy(self):
        with patch(
            "app.auth.get_http_headers",
            return_value={"x-service-token": "health-token"},
        ):
            with self.assertRaises(PermissionError):
                auth.require_tool_caller(None, "missing_tool")


if __name__ == "__main__":
    unittest.main()
