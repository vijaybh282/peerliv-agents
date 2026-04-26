import asyncio
import unittest
from unittest.mock import patch

from app.config import settings
from app.tools.community_tools import (
    _format_search_results,
    _maybe_merge_hybrid_results,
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


if __name__ == "__main__":
    unittest.main()
