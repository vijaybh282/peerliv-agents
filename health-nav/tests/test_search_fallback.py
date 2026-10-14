from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.config import settings
from app.tools.community_tools import search_posts

SEMANTIC = "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics"
KEYWORD = "app.prototypes.semantic_posts.internal_api.fetch_current_search"


def _keyword_item(post_id: str, title: str = "Hair thinning is the worst part of PCOS") -> dict:
    return {
        "postId": post_id,
        "title": title,
        "excerpt": "People talk about shedding.",
        "communityId": "pcos",
        "communityName": "PCOS",
        "latencyMs": 12,
    }


class KeywordFallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch.object(settings, "use_hybrid_search", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_vector_failure_falls_back_to_keyword_results(self) -> None:
        keyword = AsyncMock(return_value=[_keyword_item("40"), _keyword_item("43", "Cystic acne from PCOS")])
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(KEYWORD, keyword):
            result = await search_posts("Search posts about hair fall", "pcos")

        self.assertEqual("fallback", result.status)
        self.assertEqual(["40", "43"], [item["postId"] for item in result.items])
        self.assertIn("Hair thinning is the worst part of PCOS", result.text)
        self.assertNotIn("could not reach", result.text)
        self.assertTrue(result.diagnostics["fallbackUsed"])
        self.assertEqual("sql_fallback", result.diagnostics["searchMode"])
        self.assertIn("RuntimeError", result.diagnostics["fallbackReason"])
        self.assertEqual("keyword_fallback", result.items[0]["source"])

    async def test_trace_metadata_says_how_the_search_actually_ran(self) -> None:
        from app.prototypes.semantic_posts.service import (
            SemanticSearchDiagnostics,
            SemanticSearchResponse,
        )

        in_process = SemanticSearchResponse(items=[], diagnostics=SemanticSearchDiagnostics())
        with patch(SEMANTIC, return_value=in_process):
            semantic = await search_posts("Search posts about hair fall", "pcos")
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(
            KEYWORD, AsyncMock(return_value=[_keyword_item("40")])
        ):
            fallback = await search_posts("Search posts about hair fall", "pcos")

        self.assertEqual("in_process", semantic.timing["metadata"]["transport"])
        self.assertEqual("http", fallback.timing["metadata"]["transport"])

    async def test_fallback_keeps_the_community_scope_and_normalized_query(self) -> None:
        keyword = AsyncMock(return_value=[_keyword_item("40")])
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(KEYWORD, keyword):
            await search_posts("Search posts about hair fall", "pcos", trace_id="trace-9")

        kwargs = keyword.call_args.kwargs
        self.assertEqual("hair fall", kwargs["query"])
        self.assertEqual("pcos", kwargs["community_id"])
        self.assertEqual("trace-9", kwargs["trace_id"])

    async def test_fallback_excludes_posts_already_shown(self) -> None:
        keyword = AsyncMock(return_value=[_keyword_item("40"), _keyword_item("43"), _keyword_item("44")])
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(KEYWORD, keyword):
            result = await search_posts(
                "Search posts about hair fall", "pcos", exclude_post_ids=["40"]
            )

        self.assertEqual(["43", "44"], [item["postId"] for item in result.items])

    async def test_semantic_timeout_falls_back_and_keeps_the_error_type(self) -> None:
        keyword = AsyncMock(return_value=[_keyword_item("40")])
        with patch(SEMANTIC, side_effect=asyncio.TimeoutError()), patch(KEYWORD, keyword):
            result = await search_posts("Search posts about hair fall", "pcos")

        self.assertEqual("fallback", result.status)
        self.assertEqual("search_posts_timeout", result.diagnostics["fallbackReason"])
        self.assertEqual("TimeoutError", result.diagnostics["errorType"])

    async def test_when_the_fallback_also_fails_the_original_failure_is_reported(self) -> None:
        keyword = AsyncMock(side_effect=RuntimeError("api down"))
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(KEYWORD, keyword):
            failed = await search_posts("Search posts about hair fall", "pcos")
        with patch(SEMANTIC, side_effect=asyncio.TimeoutError()), patch(KEYWORD, keyword):
            timed_out = await search_posts("Search posts about hair fall", "pcos")

        self.assertEqual("failed", failed.status)
        self.assertIn("could not reach the semantic index", failed.text)
        self.assertEqual("timeout", timed_out.status)
        self.assertIn("taking longer than expected", timed_out.text)

    async def test_an_empty_keyword_fallback_reports_no_matches(self) -> None:
        with patch(SEMANTIC, side_effect=RuntimeError("qdrant down")), patch(
            KEYWORD, AsyncMock(return_value=[])
        ):
            result = await search_posts("Search posts about hair fall", "pcos")

        self.assertEqual("fallback", result.status)
        self.assertEqual("No matching posts found.", result.text)


if __name__ == "__main__":
    unittest.main()
