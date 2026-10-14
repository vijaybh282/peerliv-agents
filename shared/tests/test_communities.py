from __future__ import annotations

import unittest

from shared.communities import (
    COMMUNITY_ALIASES,
    COMMUNITY_MENTIONS,
    KNOWN_COMMUNITY_SLUGS,
    canonical_slug,
    find_mentioned_community,
    is_known_community,
    slugify,
)


class CanonicalSlugTests(unittest.TestCase):
    def test_aliases_and_spellings_map_to_the_database_slug(self) -> None:
        cases = {
            "skin health": "skin-acne",
            "Skin Health": "skin-acne",
            "Skin / Acne": "skin-acne",
            "acne-skin": "skin-acne",
            "acne_skin": "skin-acne",
            "  SKIN   acne ": "skin-acne",
            "Mental Health": "mental-health",
            "Mental Wellness": "mental-health",
            "mental-health": "mental-health",
            "Real People Not Medical Websites": "general",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(expected, canonical_slug(value))

    def test_launch_slugs_map_to_themselves(self) -> None:
        for slug in KNOWN_COMMUNITY_SLUGS:
            with self.subTest(slug=slug):
                self.assertEqual(slug, canonical_slug(slug))
                self.assertEqual(slug, canonical_slug(slug.upper()))

    def test_an_unknown_name_is_slugified_not_replaced(self) -> None:
        self.assertEqual("heart-health", canonical_slug("Heart Health"))
        self.assertEqual("unknown-community", canonical_slug("unknown-community"))
        self.assertFalse(is_known_community("heart-health"))

    def test_nothing_usable_gives_an_empty_slug(self) -> None:
        for value in (None, "", "   ", "!!!"):
            with self.subTest(value=value):
                self.assertEqual("", canonical_slug(value))

    def test_is_known_community_uses_aliases(self) -> None:
        self.assertTrue(is_known_community("skin health"))
        self.assertTrue(is_known_community("PCOS"))
        self.assertFalse(is_known_community("fitness"))

    def test_slugify(self) -> None:
        self.assertEqual("a-b-c", slugify("  A / B_c "))


class TableConsistencyTests(unittest.TestCase):
    def test_every_alias_and_mention_points_at_a_community_that_exists(self) -> None:
        for table in (COMMUNITY_ALIASES, COMMUNITY_MENTIONS):
            for phrase, slug in table.items():
                with self.subTest(phrase=phrase):
                    self.assertIn(slug, KNOWN_COMMUNITY_SLUGS)


class MentionTests(unittest.TestCase):
    def test_finds_a_community_a_sentence_names(self) -> None:
        self.assertEqual("pcos", find_mentioned_community("only show me PCOS posts"))
        self.assertEqual("diabetes", find_mentioned_community("what about blood sugar"))
        self.assertEqual("mental-health", find_mentioned_community("anything on anxiety"))

    def test_ignores_topics_that_are_not_communities(self) -> None:
        for text in ("posts about weight gain", "heart health tips", "fitness and nutrition", "", None):
            with self.subTest(text=text):
                self.assertIsNone(find_mentioned_community(text))


if __name__ == "__main__":
    unittest.main()
