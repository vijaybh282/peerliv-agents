from __future__ import annotations

import asyncio
import unittest
from unittest.mock import MagicMock, patch

import httpx
from fastapi import HTTPException

from app.config import settings
from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.prototypes.semantic_posts.internal_api import fetch_visible_post_ids
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.reconcile import ReconcileError, reconcile_posts
from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics
from app.routers.semantic_posts import ReconcilePostsRequest, reconcile_posts as reconcile_endpoint


def _result(post_id: str, score: float = 0.6) -> SemanticPostResult:
    return SemanticPostResult(
        post_id=post_id,
        title=f"Title {post_id}",
        excerpt=f"Unique body {post_id}",
        community_id="pcos",
        community_name="PCOS",
        category_id=1,
        category_name="PCOS",
        tags=[],
        created_at="2026-06-01T00:00:00Z",
        status="published",
        visibility="public",
        score=score,
    )


class FetchVisiblePostIdsTests(unittest.TestCase):
    def _client(self, handler):
        transport = httpx.MockTransport(handler)
        real = httpx.Client
        return patch(
            "app.prototypes.semantic_posts.internal_api.httpx.Client",
            lambda **kwargs: real(transport=transport, **{k: v for k, v in kwargs.items() if k != "verify"}),
        )

    def test_the_visible_ids_come_back_as_a_set(self) -> None:
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["token"] = request.headers.get("x-service-token")
            seen["body"] = request.content
            return httpx.Response(200, json={"visibleIds": ["1", "3"]})

        with self._client(handler):
            visible = fetch_visible_post_ids(["1", "2", "3", "1"])

        self.assertEqual({"1", "3"}, visible)
        self.assertTrue(seen["url"].endswith("/api/internal/ai/posts/visible-ids"))
        self.assertEqual(b'{"postIds":["1","2","3"]}', seen["body"].replace(b" ", b""))

    def test_ids_are_sent_in_batches(self) -> None:
        sizes = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            ids = json.loads(request.content)["postIds"]
            sizes.append(len(ids))
            return httpx.Response(200, json={"visibleIds": ids})

        with self._client(handler):
            visible = fetch_visible_post_ids([str(i) for i in range(1, 1202)])

        self.assertEqual([500, 500, 201], sizes)
        self.assertEqual(1201, len(visible))

    def test_nothing_is_asked_for_an_empty_list(self) -> None:
        self.assertEqual(set(), fetch_visible_post_ids([]))

    def test_an_error_response_returns_none(self) -> None:
        with self._client(lambda request: httpx.Response(401)):
            self.assertIsNone(fetch_visible_post_ids(["1"]))

    def test_a_network_error_returns_none(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        with self._client(handler):
            self.assertIsNone(fetch_visible_post_ids(["1"]))


class SearchValidationTests(unittest.TestCase):
    def _search(self, *, visible, enabled=True):
        clear_semantic_search_caches()
        results = [_result("1", 0.7), _result("2", 0.65), _result("3", 0.6)]
        with (
            patch.object(settings, "semantic_validate_posts", enabled),
            patch.object(settings, "semantic_topic_rerank_weight", 0.0),
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=results),
            patch("app.prototypes.semantic_posts.service.fetch_visible_post_ids", return_value=visible) as fetch,
        ):
            response = semantic_search_posts_with_diagnostics(query="pcos help", top_k=3, community_id="pcos")
        return response, fetch

    def test_a_post_the_api_no_longer_shows_is_removed(self) -> None:
        response, _ = self._search(visible={"1", "3"})

        self.assertEqual(["1", "3"], [item.post_id for item in response.items])
        self.assertEqual(1, response.diagnostics.stale_removed_count)
        self.assertEqual("ok", response.diagnostics.visibility_check)

    def test_when_the_api_cannot_be_asked_results_are_kept(self) -> None:
        response, _ = self._search(visible=None)

        self.assertEqual(["1", "2", "3"], [item.post_id for item in response.items])
        self.assertEqual("unavailable", response.diagnostics.visibility_check)
        self.assertEqual(0, response.diagnostics.stale_removed_count)

    def test_when_switched_off_the_api_is_not_asked(self) -> None:
        response, fetch = self._search(visible=set(), enabled=False)

        self.assertEqual(3, len(response.items))
        fetch.assert_not_called()
        self.assertEqual("disabled", response.diagnostics.visibility_check)

    def test_the_diagnostics_are_reported(self) -> None:
        response, _ = self._search(visible={"1"})

        payload = response.diagnostics.to_dict()
        self.assertEqual(2, payload["staleRemovedCount"])
        self.assertEqual("ok", payload["visibilityCheck"])


class ReconcileTests(unittest.TestCase):
    def _run(self, indexed, visible, **kwargs):
        with (
            patch("app.prototypes.semantic_posts.reconcile.iter_indexed_post_ids", return_value=iter(indexed)),
            patch("app.prototypes.semantic_posts.reconcile.fetch_visible_post_ids", return_value=visible),
            patch("app.prototypes.semantic_posts.reconcile.delete_posts", return_value=len(indexed)) as delete,
        ):
            return reconcile_posts(**kwargs), delete

    def test_a_dry_run_reports_orphans_and_deletes_nothing(self) -> None:
        result, delete = self._run(["1", "2", "3", "4"], {"1", "2", "3"})

        self.assertEqual((4, 1, 0, True), (result["indexed"], result["orphaned"], result["deleted"], result["dryRun"]))
        self.assertEqual(["4"], result["orphanSample"])
        delete.assert_not_called()

    def test_delete_removes_only_the_orphans(self) -> None:
        with (
            patch("app.prototypes.semantic_posts.reconcile.iter_indexed_post_ids", return_value=iter(["1", "2", "3", "4"])),
            patch("app.prototypes.semantic_posts.reconcile.fetch_visible_post_ids", return_value={"1", "2", "3"}),
            patch("app.prototypes.semantic_posts.reconcile.delete_posts", return_value=1) as delete,
        ):
            result = reconcile_posts(delete=True)

        self.assertEqual(1, result["deleted"])
        self.assertEqual(["4"], list(delete.call_args.args[0]))

    def test_nothing_is_deleted_when_the_index_is_clean(self) -> None:
        result, delete = self._run(["1", "2"], {"1", "2"}, delete=True)

        self.assertEqual(0, result["orphaned"])
        delete.assert_not_called()

    def test_a_wipe_of_most_of_the_index_is_refused(self) -> None:
        with self.assertRaises(ReconcileError):
            self._run(["1", "2", "3", "4"], set(), delete=True)

    def test_the_wipe_guard_can_be_raised_on_purpose(self) -> None:
        result, delete = self._run(["1", "2"], set(), delete=True, max_delete_fraction=1.0)

        self.assertEqual(2, result["orphaned"])
        delete.assert_called_once()

    def test_duplicate_ids_are_counted_once(self) -> None:
        result, _ = self._run(["1", "1", "2"], {"1"})

        self.assertEqual((2, 1), (result["indexed"], result["orphaned"]))

    def test_an_unreachable_api_changes_nothing(self) -> None:
        with self.assertRaises(ReconcileError):
            self._run(["1"], None, delete=True)


class ReconcileEndpointTests(unittest.TestCase):
    def test_the_endpoint_returns_the_result_and_defaults_to_a_dry_run(self) -> None:
        result = {"collection": "c", "indexed": 3, "orphaned": 1, "orphanSample": ["3"], "deleted": 0, "dryRun": True}
        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.semantic_posts.reconcile.reconcile_posts", return_value=result) as run,
        ):
            response = asyncio.run(reconcile_endpoint(ReconcilePostsRequest(), "token"))

        run.assert_called_once_with(delete=False)
        self.assertEqual(1, response.orphaned)
        self.assertTrue(response.dry_run)

    def test_a_refused_reconcile_is_a_409(self) -> None:
        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.semantic_posts.reconcile.reconcile_posts", side_effect=ReconcileError("no")),
        ):
            with self.assertRaises(HTTPException) as context:
                asyncio.run(reconcile_endpoint(ReconcilePostsRequest(delete=True), "token"))

        self.assertEqual(409, context.exception.status_code)


if __name__ == "__main__":
    unittest.main()


class TraceMetadataTests(unittest.TestCase):
    def test_the_visibility_check_reaches_the_search_trace(self) -> None:
        from app.tools.community_tools import _search_tool_timing

        timing = _search_tool_timing(
            duration_ms=10,
            status="succeeded",
            result_count=2,
            normalized_query="q",
            community_filter=None,
            diagnostics={"staleRemovedCount": 1, "visibilityCheck": "ok", "searchMode": "qdrant_semantic"},
        )

        self.assertEqual(1, timing["metadata"]["staleRemovedCount"])
        self.assertEqual("ok", timing["metadata"]["visibilityCheck"])
