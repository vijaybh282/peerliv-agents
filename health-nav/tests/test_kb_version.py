from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.config import settings
from app.prototypes.trusted_knowledge import kb_version
from app.prototypes.trusted_knowledge.kb_version import clear_kb_version_cache, current_kb_version
from app.prototypes.trusted_knowledge.semantic_cache import scope_for_state
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState


def _point(knowledge_id="hba1c", status="approved", updated="2026-06-01T00:00:00Z", deprecated=None, due="2099-01-01T00:00:00Z"):
    return SimpleNamespace(
        payload={
            "knowledgeId": knowledge_id,
            "reviewStatus": status,
            "updatedAtUtc": updated,
            "deprecatedAtUtc": deprecated,
            "refreshDueAtUtc": due,
        }
    )


def _client(points, exists=True):
    client = MagicMock()
    client.collection_exists.return_value = exists
    client.scroll.return_value = (points, None)
    return client


def _version(points, *, pinned="", exists=True):
    clear_kb_version_cache()
    with (
        patch.object(settings, "trusted_kb_version", pinned),
        patch.object(kb_version, "create_client", return_value=_client(points, exists)),
    ):
        return current_kb_version()


class KbVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_kb_version_cache()

    def tearDown(self) -> None:
        clear_kb_version_cache()

    def test_a_pinned_version_is_used_as_is(self) -> None:
        self.assertEqual("v7", _version([_point()], pinned=" v7 "))

    def test_the_same_content_gives_the_same_version(self) -> None:
        self.assertEqual(_version([_point("a"), _point("b")]), _version([_point("b"), _point("a")]))

    def test_editing_an_article_changes_the_version(self) -> None:
        before = _version([_point(updated="2026-06-01T00:00:00Z")])
        after = _version([_point(updated="2026-07-01T00:00:00Z")])

        self.assertNotEqual(before, after)

    def test_deprecating_an_article_changes_the_version(self) -> None:
        self.assertNotEqual(
            _version([_point()]),
            _version([_point(deprecated="2026-07-01T00:00:00Z")]),
        )

    def test_adding_an_article_changes_the_version(self) -> None:
        self.assertNotEqual(_version([_point("a")]), _version([_point("a"), _point("b")]))

    def test_an_article_passing_its_refresh_date_changes_the_version(self) -> None:
        self.assertNotEqual(
            _version([_point(due="2099-01-01T00:00:00Z")]),
            _version([_point(due="2020-01-01T00:00:00Z")]),
        )

    def test_a_missing_collection_has_its_own_version(self) -> None:
        self.assertEqual("kb-empty", _version([], exists=False))

    def test_when_the_content_cannot_be_read_there_is_no_version(self) -> None:
        clear_kb_version_cache()
        client = MagicMock()
        client.collection_exists.side_effect = RuntimeError("qdrant down")
        with (
            patch.object(settings, "trusted_kb_version", ""),
            patch.object(kb_version, "create_client", return_value=client),
        ):
            self.assertIsNone(current_kb_version())

    def test_the_content_is_only_read_once_a_minute(self) -> None:
        clear_kb_version_cache()
        client = _client([_point()])
        with (
            patch.object(settings, "trusted_kb_version", ""),
            patch.object(kb_version, "create_client", return_value=client),
        ):
            first = current_kb_version()
            second = current_kb_version()

        self.assertEqual(first, second)
        self.assertEqual(1, client.scroll.call_count)

    def test_reading_pages_until_the_end(self) -> None:
        clear_kb_version_cache()
        client = MagicMock()
        client.collection_exists.return_value = True
        client.scroll.side_effect = [([_point("a")], "next"), ([_point("b")], None)]
        with (
            patch.object(settings, "trusted_kb_version", ""),
            patch.object(kb_version, "create_client", return_value=client),
        ):
            version = current_kb_version()

        self.assertTrue(version.startswith("kb-2-"))
        self.assertEqual(2, client.scroll.call_count)


class CacheScopeTests(unittest.TestCase):
    def _state(self) -> AgentState:
        return AgentState(
            request=ChatRequest(userId="u1", message="what does hba1c mean in diabetes"),
            trace_id="t1",
        )

    def test_the_scope_carries_the_derived_version(self) -> None:
        with patch("app.prototypes.trusted_knowledge.semantic_cache.current_kb_version", return_value="kb-3-abc"):
            scope = scope_for_state(self._state())

        self.assertEqual("kb-3-abc", scope.kb_version)

    def test_without_a_version_nothing_is_cached(self) -> None:
        with patch("app.prototypes.trusted_knowledge.semantic_cache.current_kb_version", return_value=None):
            self.assertIsNone(scope_for_state(self._state()))


if __name__ == "__main__":
    unittest.main()
