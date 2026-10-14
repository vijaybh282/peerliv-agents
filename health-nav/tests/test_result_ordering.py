from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import settings
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.service import _drop_duplicate_results, _rerank_and_validate


def _evaluation(relevance_score: int) -> SimpleNamespace:
    return SimpleNamespace(
        relevanceScore=relevance_score,
        matchedTerms=(), matchedStrongTerms=(), matchedRelatedTerms=(), negativeMatches=(),
        communityMatchType="", label="", reason="",
    )


def _result(post_id: str, title: str, score: float, excerpt: str = "", community: str = "pcos") -> SemanticPostResult:
    return SemanticPostResult(
        post_id=post_id,
        title=title,
        excerpt=excerpt or f"Unique body text for {post_id}",
        community_id=community,
        community_name=community,
        category_id=1,
        category_name=community,
        tags=[],
        created_at="2026-06-01T00:00:00Z",
        status="published",
        visibility="public",
        score=score,
    )


class DropDuplicateResultsTests(unittest.TestCase):
    def test_a_repeated_title_keeps_only_the_first_copy(self) -> None:
        kept = _drop_duplicate_results([
            _result("1", "Hair thinning is the worst part", 0.6),
            _result("2", "Hair thinning is the worst part", 0.5),
            _result("3", "Something else", 0.4),
        ])

        self.assertEqual(["1", "3"], [r.post_id for r in kept])

    def test_title_case_punctuation_and_html_do_not_hide_a_duplicate(self) -> None:
        kept = _drop_duplicate_results([
            _result("1", "How often should thyroid levels be tested?", 0.6),
            _result("2", "<b>how OFTEN should thyroid levels be tested</b>!!", 0.5),
        ])

        self.assertEqual(["1"], [r.post_id for r in kept])

    def test_the_same_opening_text_under_an_edited_title_is_a_duplicate(self) -> None:
        body = (
            "I started metformin last month and the stomach cramps are constant, mostly after dinner and "
            "sometimes through the night. My doctor says it should settle down but it has been four weeks."
        )
        kept = _drop_duplicate_results([
            _result("1", "Metformin stomach issues", 0.6, body),
            _result("2", "Metformin stomach issues - please help", 0.5, body + " Any tips welcome."),
        ])

        self.assertEqual(["1"], [r.post_id for r in kept])

    def test_distinct_posts_are_all_kept_in_order(self) -> None:
        results = [_result(str(i), f"Title {i}", 0.5) for i in range(4)]

        self.assertEqual(["0", "1", "2", "3"], [r.post_id for r in _drop_duplicate_results(results)])

    def test_posts_with_empty_titles_and_excerpts_are_not_merged(self) -> None:
        results = [_result("1", "", 0.5, " "), _result("2", "", 0.4, " ")]
        results[0] = _result("1", "", 0.5, "<p></p>")
        results[1] = _result("2", "", 0.4, "<p></p>")

        self.assertEqual(2, len(_drop_duplicate_results(results)))


class TopicWeightOrderingTests(unittest.TestCase):
    def _order(self, weight: float, community: str | None = None) -> list[str]:
        results = [
            _result("close", "Gentle walking after meals", 0.55, community="diabetes"),
            _result("hub", "Blood sugar spikes after eating sugar", 0.50, community="diabetes"),
        ]
        with patch.object(settings, "semantic_topic_rerank_weight", weight):
            ranked = _rerank_and_validate(results, "blood sugar spikes after eating", community, None)
        return [r.post_id for r in ranked]

    def _ranked(self, weight: float, close_score: float, hub_score: float, hub_relevance: int) -> list[str]:
        results = [_result("close", "a", close_score), _result("hub", "b", hub_score)]
        with (
            patch(
                "app.prototypes.semantic_posts.service.evaluate_result",
                side_effect=lambda result, topic: _evaluation(hub_relevance if result.post_id == "hub" else 0),
            ),
            patch.object(settings, "semantic_topic_rerank_weight", weight),
        ):
            return [r.post_id for r in _rerank_and_validate(results, "q", None, None)]

    def test_zero_weight_orders_by_cosine_similarity_alone(self) -> None:
        self.assertEqual(["close", "hub"], self._order(0.0))

    def test_a_huge_weight_lets_the_topic_score_decide(self) -> None:
        self.assertEqual(["hub", "close"], self._ranked(1000.0, 0.55, 0.50, 5))

    def test_a_small_weight_does_not_override_a_clear_similarity_lead(self) -> None:
        # 0.60 vs 0.50 + 0.01 * 4 = 0.54: the closer post stays first.
        self.assertEqual(["close", "hub"], self._ranked(0.01, 0.60, 0.50, 4))

    def test_a_small_weight_still_breaks_a_near_tie(self) -> None:
        # 0.52 vs 0.51 + 0.01 * 4 = 0.55: the topic score decides when similarity is close.
        self.assertEqual(["hub", "close"], self._ranked(0.01, 0.52, 0.51, 4))

    def test_the_default_weight_is_small(self) -> None:
        self.assertLessEqual(settings.semantic_topic_rerank_weight, 0.05)


if __name__ == "__main__":
    unittest.main()
