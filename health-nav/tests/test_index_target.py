from __future__ import annotations

import asyncio
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.prototypes.semantic_posts import target
from app.prototypes.semantic_posts.target import _host, confirmed, describe_target, format_target

HEALTH_NAV = Path(__file__).resolve().parents[1]


class HostTests(unittest.TestCase):
    def test_only_the_host_is_kept(self) -> None:
        cases = {
            "https://abc.ap-south-1-0.aws.cloud.qdrant.io": "abc.ap-south-1-0.aws.cloud.qdrant.io",
            "https://abc.cloud.qdrant.io:6333/collections?x=1": "abc.cloud.qdrant.io:6333",
            "https://user:secret@api.example.com/path/to?token=abc": "api.example.com",
            "https://localhost:7025": "localhost:7025",
            "api.example.com": "api.example.com",
            "": "(not set)",
            "   ": "(not set)",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(expected, _host(url))

    def test_credentials_in_a_url_are_never_shown(self) -> None:
        self.assertNotIn("secret", _host("https://user:secret@api.example.com/x"))


class DescribeTests(unittest.TestCase):
    def values(self, **overrides):
        base = dict(
            app_env="prod",
            peerliv_api_base="https://api.example.com",
            qdrant_url="https://abc.cloud.qdrant.io",
            qdrant_posts_collection="peerliv-prod",
            azure_openai_embedding_deployment="embed-3",
            azure_openai_embedding_model="text-embedding-3-small",
            azure_openai_embedding_dimensions="",
            azure_openai_endpoint="https://oai.example.com/",
            qdrant_api_key="QDRANT-KEY-123",
            peerliv_internal_api_token="INTERNAL-TOKEN-456",
            azure_openai_api_key="AZURE-KEY-789",
        )
        base.update(overrides)
        return patch.multiple(settings, **base)

    def test_it_names_the_environment_hosts_collection_and_embedding_model(self) -> None:
        with self.values():
            text = format_target()

        for expected in ("prod", "api.example.com", "abc.cloud.qdrant.io", "peerliv-prod", "embed-3", "text-embedding-3-small", "oai.example.com"):
            self.assertIn(expected, text)

    def test_no_key_or_token_is_ever_printed(self) -> None:
        with self.values():
            text = format_target()

        for secret in ("QDRANT-KEY-123", "INTERNAL-TOKEN-456", "AZURE-KEY-789"):
            self.assertNotIn(secret, text)

    def test_a_setting_that_is_not_set_says_so(self) -> None:
        with self.values(azure_openai_embedding_deployment="", azure_openai_endpoint="", azure_openai_embedding_dimensions=""):
            described = describe_target()

        self.assertEqual("(not set)", described["embedding deployment"])
        self.assertEqual("(not set)", described["embedding service"])
        self.assertEqual("(model default)", described["embedding dimensions"])

    def test_it_follows_the_configured_collection_name(self) -> None:
        with self.values(qdrant_posts_collection="peerliv-prod"):
            self.assertIn("peerliv-prod", format_target())
        with self.values(qdrant_posts_collection="peerliv_peer_posts"):
            self.assertIn("peerliv_peer_posts", format_target())


class ConfirmTests(unittest.TestCase):
    def test_yes_flag_skips_the_question(self) -> None:
        ask = MagicMock()

        self.assertTrue(confirmed(assume_yes=True, interactive=False, ask=ask))
        ask.assert_not_called()

    def test_without_a_terminal_and_without_yes_the_answer_is_no(self) -> None:
        ask = MagicMock()

        self.assertFalse(confirmed(assume_yes=False, interactive=False, ask=ask))
        ask.assert_not_called()

    def test_only_a_typed_yes_continues(self) -> None:
        for answer, expected in (("yes", True), ("YES", True), ("  Yes ", True), ("y", False), ("", False), ("no", False), ("yess", False)):
            with self.subTest(answer=answer):
                self.assertEqual(expected, confirmed(assume_yes=False, interactive=True, ask=lambda _: answer))


class ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(HEALTH_NAV / "scripts"))
        import index_qdrant_posts

        cls.script = index_qdrant_posts

    def run_script(self, *argv: str, tty: bool = False, fetched=None):
        fetch = AsyncMock(return_value=fetched if fetched is not None else [])
        out, err = io.StringIO(), io.StringIO()
        stdin = MagicMock()
        stdin.isatty.return_value = tty
        code = None
        with (
            patch.object(sys, "argv", ["index_qdrant_posts.py", *argv]),
            patch.object(sys, "stdin", stdin),
            patch.object(self.script, "fetch_indexable_posts", fetch),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                asyncio.run(self.script.main())
            except SystemExit as exc:
                code = exc.code
        return code, fetch, out.getvalue(), err.getvalue()

    def test_a_full_rebuild_with_no_terminal_and_no_yes_writes_and_reads_nothing(self) -> None:
        code, fetch, _, err = self.run_script("--recreate")

        self.assertEqual(2, code)
        fetch.assert_not_called()
        self.assertIn("Target of this run", err)
        self.assertIn("Nothing was written", err)

    def test_the_target_is_printed_before_anything_else(self) -> None:
        _, _, _, err = self.run_script("--recreate")

        self.assertIn("QDRANT_POSTS_COLLECTION", err)
        self.assertIn("will build", err)
        self.assertIn(settings.qdrant_posts_collection + "_v", err)

    def test_a_dry_run_shows_the_target_and_needs_no_confirmation(self) -> None:
        code, fetch, out, err = self.run_script("--dry-run")

        self.assertIsNone(code)
        fetch.assert_called_once()
        self.assertIn("Target of this run", err)
        self.assertIn('"fetched": 0', out)

    def test_an_unconfirmed_incremental_write_is_also_refused(self) -> None:
        code, fetch, _, _ = self.run_script("--limit", "5")

        self.assertEqual(2, code)
        fetch.assert_not_called()


class NoHardCodedCollectionTests(unittest.TestCase):
    def test_the_diagnostics_do_not_hard_code_a_collection_name(self) -> None:
        source = (HEALTH_NAV / "app" / "nodes" / "handlers.py").read_text(encoding="utf-8")

        # Production uses a different collection name, so a literal here would misreport it.
        self.assertNotIn('"collection": "peerliv_peer_posts"', source)
        self.assertIn('"collection": settings.qdrant_posts_collection', source)


if __name__ == "__main__":
    unittest.main()
