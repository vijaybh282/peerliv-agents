from __future__ import annotations

import asyncio
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app.config import settings
from app.prototypes.semantic_posts import qdrant_store, rebuild
from app.prototypes.semantic_posts.models import IndexablePost
from app.routers.semantic_posts import IndexPostsRequest, index_all_posts

BASE = "peerliv_peer_posts"


def _post(post_id: int) -> IndexablePost:
    return IndexablePost(
        post_id=str(post_id), title=f"Post {post_id}", body="body", excerpt="body", community_id="pcos",
        community_name="PCOS", category_id=1, category_name="PCOS", tags=[], created_at="2026-06-01T00:00:00Z",
    )


class VersionNameTests(unittest.TestCase):
    def test_the_name_has_a_sortable_timestamp(self) -> None:
        name = rebuild.new_versioned_name(BASE, datetime(2026, 6, 1, 9, 5, 7, tzinfo=timezone.utc))

        self.assertEqual("peerliv_peer_posts_v20260601090507", name)

    def test_only_rebuild_made_collections_count_as_versions(self) -> None:
        client = MagicMock()
        names = [
            BASE, f"{BASE}_v2", f"{BASE}_v20260101000000", f"{BASE}_v20260301000000",
            f"{BASE}_v20260101000000_copy", "other_v20260101000000",
        ]
        client.get_collections.return_value = SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names])

        with patch.object(qdrant_store, "create_indexing_client", return_value=client):
            versions = qdrant_store.list_versioned_collections(BASE)

        self.assertEqual([f"{BASE}_v20260101000000", f"{BASE}_v20260301000000"], versions)


class FinishRebuildTests(unittest.TestCase):
    def _finish(self, *, versions, live, keep=2, previous="old", replaced=False):
        with (
            patch.object(rebuild, "swap_alias", return_value={"previous": previous, "replacedPlainCollection": replaced}) as swap,
            patch.object(rebuild, "clear_semantic_search_caches") as clear,
            patch.object(rebuild, "resolve_alias", return_value=live),
            patch.object(rebuild, "list_versioned_collections", return_value=versions),
            patch.object(rebuild, "delete_collection") as delete,
        ):
            result = rebuild.finish_rebuild(BASE, live, keep=keep)
        return result, swap, clear, delete

    def test_the_alias_is_swapped_and_search_caches_are_cleared(self) -> None:
        result, swap, clear, _ = self._finish(versions=["v1", "v2"], live="v2")

        swap.assert_called_once_with(BASE, "v2")
        clear.assert_called_once()
        self.assertEqual("v2", result["live"])

    def test_old_versions_are_pruned_but_one_rollback_is_kept(self) -> None:
        result, _, _, delete = self._finish(versions=["v1", "v2", "v3", "v4"], live="v4")

        self.assertEqual(["v1", "v2"], result["pruned"])
        self.assertEqual(["v1", "v2"], [call.args[0] for call in delete.call_args_list])

    def test_the_live_collection_is_never_pruned(self) -> None:
        # The alias points at v2 even though v3 sorts later (for example after a rollback).
        result, _, _, delete = self._finish(versions=["v1", "v2", "v3"], live="v2", keep=1)

        self.assertNotIn("v2", result["pruned"])
        self.assertNotIn("v2", [call.args[0] for call in delete.call_args_list])

    def test_nothing_is_pruned_when_there_is_only_one_older_version(self) -> None:
        result, _, _, delete = self._finish(versions=["v1", "v2"], live="v2")

        self.assertEqual([], result["pruned"])
        delete.assert_not_called()

    def test_a_first_move_to_aliases_reports_the_replaced_plain_collection(self) -> None:
        result, *_ = self._finish(versions=["v1"], live="v1", previous=None, replaced=True)

        self.assertTrue(result["replacedPlainCollection"])


class SwapAliasTests(unittest.TestCase):
    def _swap(self, *, aliases, plain_exists):
        client = MagicMock()
        client.get_aliases.return_value = SimpleNamespace(
            aliases=[SimpleNamespace(alias_name=a, collection_name=c) for a, c in aliases]
        )
        client.collection_exists.return_value = plain_exists
        with (
            patch.object(qdrant_store, "create_indexing_client", return_value=client),
            patch.object(qdrant_store, "clear_collection_metadata_caches"),
        ):
            result = qdrant_store.swap_alias(BASE, "new")
        return result, client

    def test_an_existing_alias_is_moved_in_one_update(self) -> None:
        result, client = self._swap(aliases=[(BASE, "old")], plain_exists=False)

        operations = client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
        self.assertEqual(2, len(operations))
        client.update_collection_aliases.assert_called_once()
        client.delete_collection.assert_not_called()
        self.assertEqual({"previous": "old", "replacedPlainCollection": False}, result)

    def test_a_plain_collection_with_the_alias_name_is_replaced_once(self) -> None:
        result, client = self._swap(aliases=[], plain_exists=True)

        client.delete_collection.assert_called_once_with(BASE)
        self.assertEqual(1, len(client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]))
        self.assertEqual({"previous": None, "replacedPlainCollection": True}, result)


class IndexAllEndpointTests(unittest.TestCase):
    def _run(self, pages, *, community_id=None, batch_size=2, index_error=None):
        queue = list(pages)
        fetch_calls = []

        async def fetch(**kwargs):
            fetch_calls.append(kwargs)
            return queue.pop(0) if queue else []

        index_calls = []

        def index(posts, **kwargs):
            index_calls.append({"ids": [p.post_id for p in posts], **kwargs})
            if index_error:
                raise index_error
            return {"indexed": len(posts), "collection": kwargs["collection_name"]}

        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.semantic_posts.internal_api.fetch_indexable_posts", fetch),
            patch("app.prototypes.semantic_posts.service.index_posts", index),
            patch("app.prototypes.semantic_posts.rebuild.finish_rebuild") as finish,
            patch("app.prototypes.semantic_posts.rebuild.abandon_rebuild") as abandon,
        ):
            error = None
            response = None
            try:
                response = asyncio.run(
                    index_all_posts(IndexPostsRequest(batch_size=batch_size, community_id=community_id), "token")
                )
            except BaseException as exc:  # noqa: BLE001 - the test inspects it
                error = exc
        return response, error, fetch_calls, index_calls, finish, abandon

    def test_a_full_rebuild_writes_a_new_collection_and_swaps_it_in(self) -> None:
        response, error, _, index_calls, finish, abandon = self._run([[_post(1), _post(2)], [_post(3)]])

        self.assertIsNone(error)
        self.assertEqual(3, response.total_indexed)
        self.assertEqual(BASE, response.collection)
        targets = {call["collection_name"] for call in index_calls}
        self.assertEqual(1, len(targets))
        self.assertRegex(next(iter(targets)), rf"^{BASE}_v\d{{14}}$")
        self.assertEqual([True, False], [call["recreate_collection"] for call in index_calls])
        finish.assert_called_once()
        self.assertEqual(next(iter(targets)), finish.call_args.args[1])
        abandon.assert_not_called()

    def test_pages_are_walked_by_id_not_by_offset(self) -> None:
        _, _, fetch_calls, *_ = self._run([[_post(5), _post(9)], [_post(12)]])

        self.assertEqual([0, 9], [call["after_post_id"] for call in fetch_calls])
        self.assertTrue(all("offset" not in call for call in fetch_calls))

    def test_a_failure_discards_the_new_collection_and_keeps_the_live_one(self) -> None:
        _, error, _, index_calls, finish, abandon = self._run(
            [[_post(1), _post(2)]], index_error=RuntimeError("embedding outage")
        )

        self.assertIsInstance(error, RuntimeError)
        finish.assert_not_called()
        abandon.assert_called_once_with(index_calls[0]["collection_name"])

    def test_an_empty_rebuild_is_refused_and_the_live_index_is_kept(self) -> None:
        _, error, _, _, finish, abandon = self._run([])

        self.assertIsInstance(error, HTTPException)
        self.assertEqual(409, error.status_code)
        finish.assert_not_called()
        abandon.assert_called_once()

    def test_a_community_run_only_adds_to_the_live_index(self) -> None:
        response, error, _, index_calls, finish, abandon = self._run([[_post(1)]], community_id="pcos")

        self.assertIsNone(error)
        self.assertEqual({BASE}, {call["collection_name"] for call in index_calls})
        self.assertEqual([False], [call["recreate_collection"] for call in index_calls])
        finish.assert_not_called()
        abandon.assert_not_called()

    def test_ids_that_do_not_advance_stop_the_walk(self) -> None:
        # A page whose ids do not move the cursor must not loop forever.
        pages = [[_post(0), _post(0)]] * 5

        response, error, fetch_calls, *_ = self._run(pages)

        self.assertIsNone(error)
        self.assertEqual(1, len(fetch_calls))


if __name__ == "__main__":
    unittest.main()
