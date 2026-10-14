from __future__ import annotations

import unittest
from unittest.mock import patch

from app.config import settings
from app.nodes.handlers import handle_intent
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.tools.community_tools import search_posts

SEMANTIC = "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics"


def _boom(*args, **kwargs):
    raise AssertionError("retrieval must not run when the search is refused for safety")


class SearchPolicyRefusesForSafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch.object(settings, "use_hybrid_search", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_retrieval_skipped_for_safety_never_reaches_the_index(self) -> None:
        with patch(SEMANTIC, side_effect=_boom):
            result = await search_posts(
                "Search posts about chest pain",
                "pcos",
                safety_metadata={"retrievalSkippedForSafety": True, "redFlagCategory": "chest_pain"},
            )

        self.assertEqual("safety_route", result.status)
        self.assertEqual([], result.items)
        self.assertEqual("safety_route", result.diagnostics["queryType"])

    async def test_a_crisis_flag_alone_is_enough(self) -> None:
        with patch(SEMANTIC, side_effect=_boom):
            result = await search_posts("anything", None, safety_metadata={"crisis": True})

        self.assertEqual("safety_route", result.status)

    async def test_without_safety_state_the_search_runs_as_before(self) -> None:
        from app.prototypes.semantic_posts.service import SemanticSearchDiagnostics, SemanticSearchResponse

        empty = SemanticSearchResponse(items=[], diagnostics=SemanticSearchDiagnostics())
        for safety in (None, {}, {"retrievalSkippedForSafety": False, "crisis": False}):
            with self.subTest(safety=safety), patch(SEMANTIC, return_value=empty) as search:
                result = await search_posts("Search posts about hair fall", "pcos", safety_metadata=safety)
                self.assertEqual("succeeded", result.status)
                search.assert_called_once()


class HandlerAnswersWithTheSafetyMessageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch.object(settings, "use_hybrid_search", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _state(self, **fields) -> AgentState:
        return AgentState(
            request=ChatRequest(userId="user-1", message="Search posts about chest pain"),
            trace_id="trace-1",
            intent="search_posts",
            **fields,
        )

    async def test_a_forced_search_with_a_red_flag_gets_the_safety_reply_not_no_results(self) -> None:
        state = self._state(safety_metadata={"retrievalSkippedForSafety": True, "redFlagCategory": "chest_pain"})

        with patch(SEMANTIC, side_effect=_boom):
            result = await handle_intent(state)

        self.assertIn("urgent real-world help", result["response_text"])
        self.assertNotIn("could not find", result["response_text"])
        self.assertEqual("safety_route", result["search_debug"]["status"])

    async def test_a_forced_search_in_a_crisis_gets_the_self_harm_reply(self) -> None:
        state = self._state(
            crisis=True,
            safety_metadata={"retrievalSkippedForSafety": True, "redFlagCategory": "self_harm"},
        )

        with patch(SEMANTIC, side_effect=_boom):
            result = await handle_intent(state)

        self.assertIn("immediate danger", result["response_text"])


if __name__ == "__main__":
    unittest.main()
