import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.config import settings
from app.tools.community_tools import (
    _format_search_results,
    _maybe_merge_hybrid_results,
    search_posts,
)


class _SemanticResult:
    def __init__(self, value):
        self.value = value

    def to_dict(self):
        return self.value


class CommunityToolsHybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_use_hybrid_search = settings.use_hybrid_search
        self.original_qdrant_weight = settings.hybrid_search_qdrant_weight
        self.original_app_env = settings.app_env

    def tearDown(self) -> None:
        settings.use_hybrid_search = self.original_use_hybrid_search
        settings.hybrid_search_qdrant_weight = self.original_qdrant_weight
        settings.app_env = self.original_app_env

    def test_hybrid_search_merges_keyword_and_qdrant_results(self):
        settings.use_hybrid_search = True
        settings.hybrid_search_qdrant_weight = 1.0
        current_items = [
            {
                "postId": "1",
                "title": "Keyword match",
                "excerpt": "Keyword excerpt",
                "communityId": "diabetes",
                "communityName": "Diabetes",
            }
        ]
        qdrant_items = [
            _SemanticResult(
                {
                    "postId": "2",
                    "title": "Semantic match",
                    "excerpt": "Semantic excerpt",
                    "communityId": "diabetes",
                    "communityName": "Diabetes",
                    "score": 0.91,
                }
            )
        ]

        with patch(
            "app.prototypes.semantic_posts.service.semantic_search_posts",
            return_value=qdrant_items,
        ):
            merged = asyncio.run(
                _maybe_merge_hybrid_results(
                    current_items=current_items,
                    query="blood sugar diet",
                    community_id="diabetes",
                    trace_id="trace-1",
                )
            )

        self.assertEqual(2, len(merged))
        self.assertEqual({"current", "qdrant"}, {item["source"] for item in merged})

    def test_hybrid_search_falls_back_to_keyword_results_on_qdrant_failure(self):
        settings.use_hybrid_search = True
        current_items = [
            {
                "postId": "1",
                "title": "Keyword match",
                "excerpt": "Keyword excerpt",
                "communityId": "diabetes",
                "communityName": "Diabetes",
            }
        ]

        with patch(
            "app.prototypes.semantic_posts.service.semantic_search_posts",
            side_effect=RuntimeError("qdrant unavailable"),
        ):
            items = asyncio.run(
                _maybe_merge_hybrid_results(
                    current_items=current_items,
                    query="blood sugar diet",
                    community_id="diabetes",
                    trace_id="trace-1",
                )
            )

        self.assertEqual(current_items, items)

    def test_search_result_format_shows_source_tag_only_in_dev(self):
        items = [
            {
                "title": "Semantic match",
                "excerpt": "Semantic excerpt",
                "communityName": "Diabetes",
                "source": "qdrant",
            }
        ]

        settings.app_env = "dev"
        self.assertEqual(
            "- Semantic match: Semantic excerpt (Diabetes) [qdrant]",
            _format_search_results(items),
        )

        settings.app_env = "prod"
        self.assertEqual(
            "- Semantic match: Semantic excerpt (Diabetes)",
            _format_search_results(items),
        )


class CommunityScopedSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.original_use_hybrid_search = settings.use_hybrid_search
        self.original_default_search_mode = settings.default_search_mode

    def tearDown(self) -> None:
        settings.use_hybrid_search = self.original_use_hybrid_search
        settings.default_search_mode = self.original_default_search_mode

    async def test_skin_acne_alias_is_passed_as_backend_community_filter(self) -> None:
        settings.use_hybrid_search = False
        settings.default_search_mode = "qdrant_semantic"
        semantic = AsyncMock(return_value=([], {}, "succeeded"))

        with patch("app.tools.community_tools._run_semantic_post_search", semantic):
            result = await search_posts("skin care", "acne-skin", trace_id="trace-1")

        semantic.assert_awaited_once()
        self.assertEqual("skin-acne", semantic.await_args.kwargs["community_id"])
        self.assertEqual("skin-acne", result.community_filter)
        self.assertEqual("No matching posts found.", result.text)

    async def test_unscoped_search_remains_cross_community(self) -> None:
        settings.use_hybrid_search = False
        settings.default_search_mode = "qdrant_semantic"
        semantic = AsyncMock(return_value=([], {}, "succeeded"))

        with patch("app.tools.community_tools._run_semantic_post_search", semantic):
            result = await search_posts("skin care", None, trace_id="trace-1")

        semantic.assert_awaited_once()
        self.assertIsNone(semantic.await_args.kwargs["community_id"])
        self.assertEqual("", result.community_filter)


if __name__ == "__main__":
    unittest.main()
