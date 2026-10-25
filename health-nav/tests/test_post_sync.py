from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from app.prototypes.semantic_posts import sync
from app.prototypes.semantic_posts.models import IndexablePost
from app.routers.semantic_posts import sync_posts_now


def _post(post_id: int) -> IndexablePost:
    return IndexablePost(
        post_id=str(post_id), title=f"Post {post_id}", body="body", excerpt="body", community_id="pcos",
        community_name="PCOS", category_id=1, category_name="PCOS", tags=[], created_at="2026-06-01T00:00:00Z",
    )


class _Env:
    """Patches the API, the embedding step and the index for one sync pass."""

    def __init__(self, pages, indexed_ids, *, index_result=None):
        self.pages = list(pages)
        self.fetch_calls = []
        self.index_calls = []
        self.deleted = []
        self.indexed_ids = indexed_ids
        self.index_result = index_result or (lambda posts: {"indexed": len(posts), "unchanged": 0})

    async def _fetch(self, **kwargs):
        self.fetch_calls.append(kwargs)
        return self.pages.pop(0) if self.pages else []

    def _index(self, posts, **kwargs):
        self.index_calls.append([p.post_id for p in posts])
        return self.index_result(posts)

    def _delete(self, ids, **kwargs):
        self.deleted.extend(ids)
        return len(ids)

    def run(self, **kwargs):
        with (
            patch.object(sync, "fetch_indexable_posts", self._fetch),
            patch.object(sync, "index_posts", self._index),
            patch.object(sync, "iter_indexed_post_ids", lambda **kw: iter(self.indexed_ids)),
            patch.object(sync, "delete_posts", self._delete),
        ):
            return asyncio.run(sync.sync_posts(**kwargs))


class SyncPassTests(unittest.TestCase):
    def test_every_visible_post_is_offered_to_the_index_page_by_page(self) -> None:
        env = _Env([[_post(i) for i in range(1, 201)], [_post(201), _post(202)]], [])

        result = env.run()

        self.assertEqual(202, result["visiblePosts"])
        self.assertEqual(202, result["indexed"])
        self.assertEqual([0, 200], [c["after_post_id"] for c in env.fetch_calls])

    def test_only_changed_posts_count_as_indexed(self) -> None:
        env = _Env([[_post(1), _post(2), _post(3)]], ["1", "2", "3"],
                   index_result=lambda posts: {"indexed": 1, "unchanged": 2})

        result = env.run()

        self.assertEqual((1, 2), (result["indexed"], result["unchanged"]))

    def test_posts_no_longer_visible_are_removed_from_the_index(self) -> None:
        env = _Env([[_post(1), _post(2), _post(3)]], ["1", "2", "3", "4"])

        result = env.run()

        self.assertEqual(["4"], env.deleted)
        self.assertEqual(1, result["removed"])
        self.assertIsNone(result["removalSkipped"])

    def test_a_clean_index_removes_nothing(self) -> None:
        env = _Env([[_post(1), _post(2)]], ["1", "2"])

        self.assertEqual(0, env.run()["removed"])
        self.assertEqual([], env.deleted)

    def test_removing_most_of_the_index_is_refused(self) -> None:
        env = _Env([[_post(1)]], ["1", "2", "3", "4"])

        result = env.run()

        self.assertEqual([], env.deleted)
        self.assertEqual("too_many_to_remove", result["removalSkipped"])

    def test_an_api_that_returns_no_posts_never_wipes_the_index(self) -> None:
        env = _Env([], ["1", "2"])

        result = env.run()

        self.assertEqual([], env.deleted)
        self.assertEqual("api_returned_no_posts", result["removalSkipped"])

    def test_an_unreadable_api_changes_nothing(self) -> None:
        async def broken(**kwargs):
            raise RuntimeError("api down")

        with (
            patch.object(sync, "fetch_indexable_posts", broken),
            patch.object(sync, "delete_posts") as delete,
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(sync.sync_posts())

        delete.assert_not_called()

    def test_ids_that_do_not_advance_stop_the_walk(self) -> None:
        env = _Env([[_post(0)] * 200] * 5, [])

        env.run()

        self.assertEqual(1, len(env.fetch_calls))


class SyncLoopTests(unittest.TestCase):
    def test_it_syncs_on_startup_then_on_the_timer_and_survives_errors(self) -> None:
        calls = {"n": 0}

        async def flaky_sync(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("temporary")
            if calls["n"] >= 4:
                raise asyncio.CancelledError()
            return {}

        async def run():
            with (
                patch.object(sync, "sync_posts", flaky_sync),
                patch.object(sync.asyncio, "sleep", AsyncMock()),
            ):
                try:
                    await sync.run_sync_loop(interval_seconds=600, on_startup=True)
                except asyncio.CancelledError:
                    pass

        asyncio.run(run())

        self.assertEqual(4, calls["n"])  # startup pass, a failing pass, then it kept going

    def test_without_a_startup_pass_the_first_sync_waits_for_the_interval(self) -> None:
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) >= 2:
                raise asyncio.CancelledError()

        async def run():
            with (
                patch.object(sync, "sync_posts", AsyncMock(return_value={})) as run_sync,
                patch.object(sync.asyncio, "sleep", fake_sleep),
            ):
                try:
                    await sync.run_sync_loop(interval_seconds=600, on_startup=False)
                except asyncio.CancelledError:
                    pass
                return run_sync.await_count

        count = asyncio.run(run())

        self.assertEqual([600, 600], sleeps)
        self.assertEqual(1, count)

    def test_the_interval_has_a_floor(self) -> None:
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            raise asyncio.CancelledError()

        async def run():
            with patch.object(sync.asyncio, "sleep", fake_sleep):
                try:
                    await sync.run_sync_loop(interval_seconds=5, on_startup=False)
                except asyncio.CancelledError:
                    pass

        asyncio.run(run())

        self.assertEqual([60], sleeps)


class SyncEndpointTests(unittest.TestCase):
    def test_the_endpoint_runs_a_pass_and_returns_the_counts(self) -> None:
        summary = {"visiblePosts": 5, "indexed": 2, "unchanged": 3, "removed": 1, "removalSkipped": None, "durationMs": 40}
        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.semantic_posts.sync.sync_posts", AsyncMock(return_value=summary)),
        ):
            response = asyncio.run(sync_posts_now("token"))

        self.assertEqual((5, 2, 3, 1), (response.visible_posts, response.indexed, response.unchanged, response.removed))

    def test_an_unreadable_api_is_a_502(self) -> None:
        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.semantic_posts.sync.sync_posts", AsyncMock(side_effect=RuntimeError("api down"))),
        ):
            with self.assertRaises(HTTPException) as context:
                asyncio.run(sync_posts_now("token"))

        self.assertEqual(502, context.exception.status_code)


if __name__ == "__main__":
    unittest.main()
