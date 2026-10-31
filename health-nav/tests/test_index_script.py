from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import index_qdrant_posts  # noqa: E402

from app.prototypes.semantic_posts import qdrant_store  # noqa: E402
from app.prototypes.semantic_posts.models import IndexablePost  # noqa: E402


def _post(post_id: int) -> IndexablePost:
    return IndexablePost(
        post_id=str(post_id), title="t", body="b", excerpt="b", community_id="pcos", community_name="PCOS",
        category_id=1, category_name="PCOS", tags=[], created_at="2026-06-01T00:00:00Z",
    )


class RecreateAliasTests(unittest.TestCase):
    def test_recreating_through_an_alias_rebuilds_the_collection_it_points_at(self) -> None:
        client = MagicMock()
        client.collection_exists.return_value = True
        with (
            patch.object(qdrant_store, "create_indexing_client", return_value=client),
            patch.object(qdrant_store, "resolve_alias", return_value="posts_v20260101000000"),
            patch.object(qdrant_store, "clear_collection_metadata_caches"),
            patch.object(qdrant_store, "_ensure_payload_indexes") as indexes,
            patch.object(qdrant_store, "_qdrant_imports", return_value=(Mock(), Mock())),
        ):
            qdrant_store.ensure_collection(vector_size=4, collection_name="posts", recreate=True)

        client.delete_collection.assert_called_once_with("posts_v20260101000000")
        self.assertEqual("posts_v20260101000000", client.create_collection.call_args.kwargs["collection_name"])
        self.assertEqual("posts_v20260101000000", indexes.call_args.args[1])

    def test_recreating_a_plain_collection_is_unchanged(self) -> None:
        client = MagicMock()
        client.collection_exists.return_value = True
        with (
            patch.object(qdrant_store, "create_indexing_client", return_value=client),
            patch.object(qdrant_store, "resolve_alias", return_value=None),
            patch.object(qdrant_store, "clear_collection_metadata_caches"),
            patch.object(qdrant_store, "_ensure_payload_indexes"),
            patch.object(qdrant_store, "_qdrant_imports", return_value=(Mock(), Mock())),
        ):
            qdrant_store.ensure_collection(vector_size=4, collection_name="posts", recreate=True)

        client.delete_collection.assert_called_once_with("posts")


class IndexScriptTests(unittest.TestCase):
    def _run(self, argv, pages, *, index_error=None):
        queue = list(pages)

        async def fetch(**kwargs):
            return queue.pop(0) if queue else []

        index = Mock(side_effect=index_error) if index_error else Mock(
            side_effect=lambda posts, **kw: {"indexed": len(posts), "skipped": 0}
        )
        with (
            # These runs stand for a deliberate one, so they pass --yes: without it the script writes nothing.
            patch.object(sys, "argv", ["index_qdrant_posts.py", "--yes", *argv]),
            patch.object(index_qdrant_posts, "fetch_indexable_posts", fetch),
            patch.object(index_qdrant_posts, "index_posts", index),
            patch.object(index_qdrant_posts, "finish_rebuild", return_value={"previous": None, "pruned": [], "replacedPlainCollection": False}) as finish,
            patch.object(index_qdrant_posts, "abandon_rebuild") as abandon,
        ):
            error = None
            try:
                asyncio.run(index_qdrant_posts.main())
            except BaseException as exc:  # noqa: BLE001 - inspected by the test
                error = exc
        return error, index, finish, abandon

    def test_recreate_builds_a_new_collection_and_swaps_it_in(self) -> None:
        error, index, finish, abandon = self._run(["--recreate", "--batch-size", "2"], [[_post(1), _post(2)], [_post(3)]])

        self.assertIsNone(error)
        targets = {call.kwargs["collection_name"] for call in index.call_args_list}
        self.assertEqual(1, len(targets))
        self.assertRegex(next(iter(targets)), r"_v\d{14}$")
        self.assertEqual([True, False], [call.kwargs["recreate_collection"] for call in index.call_args_list])
        finish.assert_called_once()
        abandon.assert_not_called()

    def test_a_failure_discards_the_new_collection(self) -> None:
        error, _, finish, abandon = self._run(["--recreate"], [[_post(1)]], index_error=ValueError("embedding outage"))

        self.assertIsInstance(error, ValueError)
        finish.assert_not_called()
        abandon.assert_called_once()

    def test_recreate_with_a_limit_is_refused(self) -> None:
        error, index, finish, _ = self._run(["--recreate", "--limit", "10"], [[_post(1)]])

        self.assertIsInstance(error, SystemExit)
        self.assertEqual(2, error.code)
        index.assert_not_called()
        finish.assert_not_called()

    def test_a_plain_run_adds_to_the_live_index(self) -> None:
        error, index, finish, abandon = self._run(["--limit", "5"], [[_post(1)]])

        self.assertIsNone(error)
        self.assertEqual(False, index.call_args.kwargs["recreate_collection"])
        self.assertNotRegex(index.call_args.kwargs["collection_name"], r"_v\d{14}$")
        finish.assert_not_called()
        abandon.assert_not_called()


if __name__ == "__main__":
    unittest.main()
