import unittest

from app.services.search_mode_policy import (
    SearchConfig,
    SearchMode,
    SearchQueryType,
    choose_search_mode,
    classify_search_query_type,
    normalize_search_query,
)


class SearchModePolicyTests(unittest.TestCase):
    def test_normalize_search_query_removes_search_prefixes_and_punctuation(self) -> None:
        self.assertEqual("diets for pcos", normalize_search_query("Search diets for PCOS"))
        self.assertEqual(
            "blood sugar after meals",
            normalize_search_query("Find posts about blood sugar after meals"),
        )
        self.assertEqual(
            "people felt the same after metformin",
            normalize_search_query("people felt the same after metformin?"),
        )

    def test_classify_broad_and_keyword_queries(self) -> None:
        self.assertEqual(
            SearchQueryType.BROAD_TOPIC_LOOKUP,
            classify_search_query_type("diets for pcos"),
        )
        self.assertEqual(
            SearchQueryType.BROAD_TOPIC_LOOKUP,
            classify_search_query_type("blood sugar after meals"),
        )
        self.assertEqual(
            SearchQueryType.KEYWORD_RICH_LOOKUP,
            classify_search_query_type("find diabetes posts about cgm alarms"),
        )

    def test_classify_lived_experience_and_followup_queries(self) -> None:
        self.assertEqual(
            SearchQueryType.LIVED_EXPERIENCE_LOOKUP,
            classify_search_query_type("people felt the same after metformin"),
        )
        self.assertEqual(
            SearchQueryType.LIVED_EXPERIENCE_LOOKUP,
            classify_search_query_type("did anyone feel scared after diagnosis"),
        )
        self.assertEqual(
            SearchQueryType.FOLLOW_UP_LOOKUP,
            classify_search_query_type("summarize top 3"),
        )

    def test_choose_search_mode_safety_and_non_search(self) -> None:
        config = SearchConfig(use_hybrid_search=True)
        safety = choose_search_mode(
            "I have chest pain and cannot breathe",
            "search_posts",
            {"requires_safety_route": True},
            config,
        )
        self.assertEqual(SearchMode.NONE, safety.searchMode)
        self.assertEqual(SearchQueryType.SAFETY_ROUTE, safety.queryType)

        unsupported = choose_search_mode("What is HbA1c?", "health_education", {}, config)
        self.assertEqual(SearchMode.NONE, unsupported.searchMode)
        self.assertEqual(SearchQueryType.UNSUPPORTED, unsupported.queryType)

    def test_choose_search_mode_uses_hybrid_only_when_rollout_enabled(self) -> None:
        enabled = choose_search_mode(
            "Search diets for PCOS",
            "search_posts",
            {},
            SearchConfig(use_hybrid_search=True),
        )
        self.assertEqual(SearchMode.HYBRID, enabled.searchMode)
        self.assertEqual(SearchQueryType.BROAD_TOPIC_LOOKUP, enabled.queryType)

        disabled = choose_search_mode(
            "Search diets for PCOS",
            "search_posts",
            {},
            SearchConfig(use_hybrid_search=False),
        )
        self.assertEqual(SearchMode.QDRANT_SEMANTIC, disabled.searchMode)
        self.assertIn("disabled", disabled.reason)

    def test_choose_search_mode_keeps_lived_experience_semantic(self) -> None:
        decision = choose_search_mode(
            "people felt the same after metformin?",
            "search_posts",
            {},
            SearchConfig(use_hybrid_search=True),
        )
        self.assertEqual(SearchMode.QDRANT_SEMANTIC, decision.searchMode)
        self.assertEqual(SearchQueryType.LIVED_EXPERIENCE_LOOKUP, decision.queryType)


if __name__ == "__main__":
    unittest.main()
