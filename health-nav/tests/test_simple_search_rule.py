from __future__ import annotations

import unittest

from app.nodes.classify import _classify_simple_search_request


class SimpleSearchRuleTests(unittest.TestCase):
    def test_plain_search_requests_are_recognised(self) -> None:
        for text in (
            "find posts about hair fall",
            "Show me posts on metformin",
            "search some discussions about sleep",
            "show threads from other people with PCOS",
        ):
            with self.subTest(text=text):
                self.assertEqual("search_posts", _classify_simple_search_request(text))

    def test_search_for_is_recognised(self) -> None:
        for text in (
            "Search for posts about hair loss due to thyroid.",
            "search for me some posts about sugar spikes",
            "find for posts about acne",
        ):
            with self.subTest(text=text):
                self.assertEqual("search_posts", _classify_simple_search_request(text))

    def test_other_requests_are_not(self) -> None:
        for text in (
            "",
            "My sugar level rises a lot after eating.",
            "what is hba1c",
            "search for a doctor",
            "show posts",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_classify_simple_search_request(text))


if __name__ == "__main__":
    unittest.main()
