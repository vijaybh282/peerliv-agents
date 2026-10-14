from __future__ import annotations

import unittest
from unittest.mock import patch

from app.config import settings
from app.services.followups import _extract_community_id
from app.tools.community_tools import normalize_community_id, search_posts

SEMANTIC = "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics"


class NormalizeCommunityIdTests(unittest.TestCase):
    def test_aliases_and_names_map_to_database_slugs(self) -> None:
        self.assertEqual("skin-acne", normalize_community_id("Skin Health"))
        self.assertEqual("mental-health", normalize_community_id("Mental Wellness"))
        self.assertEqual("pcos", normalize_community_id("PCOS"))

    def test_an_empty_id_still_means_general(self) -> None:
        self.assertEqual("general", normalize_community_id(None))
        self.assertEqual("general", normalize_community_id(""))

    def test_an_unknown_id_is_searched_as_given_not_swapped_for_general(self) -> None:
        self.assertEqual("heart-health", normalize_community_id("heart-health"))
        self.assertEqual("some-new-community", normalize_community_id("Some New Community"))

    def test_text_with_nothing_usable_means_no_filter(self) -> None:
        self.assertEqual("", normalize_community_id("!!!"))


class ExtractCommunityFromFollowUpTests(unittest.TestCase):
    def test_named_communities_are_found(self) -> None:
        cases = {
            "only in PCOS": "pcos",
            "show me thyroid posts": "thyroid",
            "within diabetes please": "diabetes",
            "skin health only": "skin-acne",
            "anything on anxiety": "mental-health",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(expected, _extract_community_id(text))

    def test_in_some_phrase_is_not_a_community(self) -> None:
        # These matched the "in <words>" pattern and used to become made-up community ids.
        for text in ("any posts in the morning", "show more from last week", "things that help in winter"):
            with self.subTest(text=text):
                self.assertIsNone(_extract_community_id(text))

    def test_topics_without_a_community_are_ignored(self) -> None:
        # heart, weight, fitness and nutrition used to map to communities that do not exist.
        for text in ("posts about weight gain", "heart health", "fitness routines", "nutrition advice"):
            with self.subTest(text=text):
                self.assertIsNone(_extract_community_id(text))

    def test_the_in_pattern_still_works_for_a_real_community_by_alias(self) -> None:
        self.assertEqual("skin-acne", _extract_community_id("only in skincare"))
        self.assertEqual("mental-health", _extract_community_id("only in mental wellness"))


class SearchUsesTheGivenCommunityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch.object(settings, "use_hybrid_search", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _searched_community(self, community_id: str | None):
        from app.prototypes.semantic_posts.service import SemanticSearchDiagnostics, SemanticSearchResponse

        empty = SemanticSearchResponse(items=[], diagnostics=SemanticSearchDiagnostics())
        with patch(SEMANTIC, return_value=empty) as search:
            result = await search_posts("Search posts about hair fall", community_id)
        return search.call_args.kwargs["community_id"], result

    async def test_a_known_community_is_passed_through(self) -> None:
        community, _ = await self._searched_community("pcos")

        self.assertEqual("pcos", community)

    async def test_an_unknown_community_is_not_replaced_by_general(self) -> None:
        community, result = await self._searched_community("heart-health")

        self.assertEqual("heart-health", community)
        self.assertEqual("heart-health", result.community_filter)

    async def test_no_community_searches_everywhere(self) -> None:
        community, _ = await self._searched_community(None)

        self.assertIsNone(community)


if __name__ == "__main__":
    unittest.main()
