from __future__ import annotations

import unittest

from app.nodes.handlers import _format_dual_lane_response
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeResult
from app.tools.community_tools import SearchPostsToolResult


def _trusted() -> TrustedKnowledgeResult:
    return TrustedKnowledgeResult.from_qdrant(
        {
            "knowledgeId": "hba1c-basics",
            "condition": "diabetes",
            "category": "condition_basic",
            "title": "What is HbA1c",
            "chunkText": "HbA1c is a blood test that reflects average blood sugar over about three months.",
            "sourceName": "Example Authority",
            "sourceUrl": "https://example.org",
            "reviewStatus": "approved",
        },
        0.9,
    )


class PeerSectionTests(unittest.TestCase):
    def test_a_peer_lane_that_was_not_searched_is_left_out_not_reported_as_empty(self) -> None:
        text = _format_dual_lane_response([_trusted()], None)

        self.assertNotIn("Related peer discussions", text)
        self.assertNotIn("I did not find", text)
        self.assertIn("General educational information", text)
        self.assertIn("Important note", text)

    def test_a_peer_lane_that_was_searched_and_found_nothing_says_so(self) -> None:
        text = _format_dual_lane_response([_trusted()], SearchPostsToolResult(text="No matching posts found."))

        self.assertIn("I did not find close peer discussions", text)

    def test_peer_results_are_shown_under_their_own_heading(self) -> None:
        peer = SearchPostsToolResult(text="- Walking after meals: it helped (Diabetes)")

        text = _format_dual_lane_response([_trusted()], peer)

        self.assertIn("Related peer discussions\nThese are community experiences, not medical advice.", text)
        self.assertIn("Walking after meals", text)
        self.assertLess(text.index("General educational information"), text.index("Related peer discussions"))


if __name__ == "__main__":
    unittest.main()
