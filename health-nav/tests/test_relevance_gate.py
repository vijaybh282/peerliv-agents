from __future__ import annotations

import unittest
from unittest.mock import patch

from app.config import settings
from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics


def _result(post_id: str, score: float, title: str | None = None) -> SemanticPostResult:
    # Titles and excerpts differ per post, otherwise duplicate suppression would merge them.
    return SemanticPostResult(
        post_id=post_id,
        title=title or f"Hair fall and PCOS, story {post_id}",
        excerpt=f"People shared what helped with shedding, account {post_id}.",
        community_id="pcos",
        community_name="PCOS",
        category_id=2,
        category_name="PCOS",
        tags=["hair fall"],
        created_at="2026-06-01T00:00:00Z",
        status="published",
        visibility="public",
        score=score,
    )


def _search(results: list[SemanticPostResult], *, min_score: float, query: str = "hair fall"):
    clear_semantic_search_caches()
    with (
        patch.object(settings, "semantic_min_score", min_score),
        patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]),
        patch("app.prototypes.semantic_posts.service.search_posts", return_value=results),
    ):
        return semantic_search_posts_with_diagnostics(query=query, top_k=5, community_id="pcos")


class RelevanceGateTests(unittest.TestCase):
    def test_results_below_the_floor_are_dropped(self) -> None:
        response = _search(
            [_result("1", 0.62), _result("2", 0.31), _result("3", 0.27), _result("4", 0.22)],
            min_score=0.30,
        )

        self.assertEqual({"1", "2"}, {item.post_id for item in response.items})
        self.assertEqual(2, response.diagnostics.below_threshold_count)
        self.assertEqual(0.30, response.diagnostics.min_score)

    def test_a_result_exactly_at_the_floor_is_kept(self) -> None:
        response = _search([_result("1", 0.30)], min_score=0.30)

        self.assertEqual(["1"], [item.post_id for item in response.items])
        self.assertEqual(0, response.diagnostics.below_threshold_count)

    def test_when_everything_is_below_the_floor_the_result_is_empty_and_explained(self) -> None:
        response = _search(
            [_result("1", 0.26), _result("2", 0.25), _result("3", 0.22)], min_score=0.30
        )

        self.assertEqual([], response.items)
        self.assertEqual("no_result", response.diagnostics.quality_label)
        self.assertEqual(3, response.diagnostics.below_threshold_count)
        self.assertIn("below the relevance floor", response.diagnostics.quality_reason)
        self.assertIn("3", response.diagnostics.quality_reason)

    def test_a_zero_floor_disables_the_gate(self) -> None:
        response = _search([_result("1", 0.05), _result("2", 0.9)], min_score=0.0)

        self.assertEqual({"1", "2"}, {item.post_id for item in response.items})
        self.assertEqual(0, response.diagnostics.below_threshold_count)

    def test_on_topic_results_pass_the_default_floor(self) -> None:
        # The default must not drop the scores on-topic queries produced in the
        # checked-in comparison report (top hits 0.43 to 0.67).
        response = _search(
            [_result("1", 0.6747), _result("2", 0.5193), _result("3", 0.4727)],
            min_score=settings.semantic_min_score,
        )

        self.assertEqual(3, len(response.items))

    def test_unrelated_query_scores_from_the_comparison_report_are_dropped_by_default(self) -> None:
        # Scores returned for "a very specific unsupported topic with no matching
        # discussions" in reports/ragas/post-search-hybrid-comparison.md.
        response = _search(
            [_result("1", 0.2601), _result("2", 0.2600), _result("3", 0.2530), _result("4", 0.2248)],
            min_score=settings.semantic_min_score,
            query="a very specific unsupported topic with no matching discussions",
        )

        self.assertEqual([], response.items)


if __name__ == "__main__":
    unittest.main()
