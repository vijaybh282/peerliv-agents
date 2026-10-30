from __future__ import annotations

import importlib
import os
import unittest
from unittest.mock import patch

import app.config as config


def _reload_with(env: dict[str, str], remove: tuple[str, ...] = ()):
    """Reload the settings with exactly this environment, ignoring any local .env file."""
    with patch.dict(os.environ, env), patch("dotenv.load_dotenv", return_value=False):
        for name in remove:
            os.environ.pop(name, None)
        return importlib.reload(config).Settings


class EnvWhitespaceTests(unittest.TestCase):
    """A secret that gained a trailing line break (easy to do when piping one into a CI setting)
    made the Qdrant URL unparseable and search fail far from the cause."""

    def setUp(self) -> None:
        self._original = (config.settings, config.Settings)

    def tearDown(self) -> None:
        # Put the original objects back: modules that imported `settings` earlier keep using them.
        config.settings, config.Settings = self._original

    def test_a_url_with_a_trailing_line_break_is_cleaned(self) -> None:
        for suffix in ("\r\n", "\n", " ", "\t", "  \r\n"):
            with self.subTest(suffix=repr(suffix)):
                s = _reload_with({"QDRANT_URL": f"https://example.cloud.qdrant.io:6333{suffix}"})
                self.assertEqual("https://example.cloud.qdrant.io:6333", s.qdrant_url)

    def test_keys_and_tokens_are_cleaned(self) -> None:
        s = _reload_with(
            {
                "QDRANT_API_KEY": "abc123\r\n",
                "AZURE_OPENAI_API_KEY": " key \n",
                "AZURE_OPENAI_ENDPOINT": "https://aoai.example.com/\r\n",
                "SERVICE_TOKEN": "tok\n",
                "PEERLIV_INTERNAL_API_TOKEN": "itok\r\n",
                "PEERLIV_API_BASE": "https://api.example.com\n",
                "MCP_SERVICE_TOKEN": "m\n",
                "MCP_SERVER_URL": "http://mcp:8003/mcp\n",
            }
        )

        self.assertEqual(
            ("abc123", "key", "https://aoai.example.com/", "tok", "itok", "https://api.example.com", "m", "http://mcp:8003/mcp"),
            (s.qdrant_api_key, s.azure_openai_api_key, s.azure_openai_endpoint, s.service_token,
             s.peerliv_internal_api_token, s.peerliv_api_base, s.mcp_service_token, s.mcp_server_url),
        )

    def test_values_without_whitespace_are_unchanged(self) -> None:
        s = _reload_with({"QDRANT_URL": "https://x.io:6333", "QDRANT_API_KEY": "k-1_2"})

        self.assertEqual(("https://x.io:6333", "k-1_2"), (s.qdrant_url, s.qdrant_api_key))

    def test_defaults_still_apply_when_unset(self) -> None:
        s = _reload_with({}, remove=("QDRANT_URL", "PEERLIV_API_BASE", "MCP_SERVER_URL", "SERVICE_TOKEN"))

        self.assertEqual("http://localhost:6333", s.qdrant_url)
        self.assertEqual("https://localhost:7025", s.peerliv_api_base)
        self.assertEqual("http://localhost:8003/mcp", s.mcp_server_url)
        self.assertEqual("", s.service_token)


if __name__ == "__main__":
    unittest.main()
