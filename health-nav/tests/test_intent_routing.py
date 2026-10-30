"""Regression tests for rule-based intent routing.

The rule path is what runs first in production, so each case asserts the intent
without any LLM: ``get_llm`` is patched to fail, which makes a miss show up as
``unknown`` instead of silently depending on a model.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.nodes.classify import classify_intent
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState


async def _classify(message: str) -> dict:
    state = AgentState(request=ChatRequest(userId="user-1", message=message), trace_id="trace-1")
    with patch("app.nodes.classify.get_llm", side_effect=RuntimeError("no LLM in routing tests")):
        return await classify_intent(state)


class PeerQuestionsAreNotHijackedByEducationRuleTests(unittest.IsolatedAsyncioTestCase):
    async def test_peer_experience_questions_go_to_peer_search(self) -> None:
        for message in (
            "Has anyone else dealt with hair fall on PCOS?",
            "Has anyone tried inositol for PCOS?",
            "Does anyone here take metformin and feel nauseous?",
            "Has anyone dealt with joint pain in the morning?",
        ):
            with self.subTest(message=message):
                result = await _classify(message)
                self.assertEqual("search_posts", result["intent"])
                self.assertNotIn("classify_intent_health_education_rule", result["steps"])

    async def test_personal_shares_naming_a_condition_are_not_education(self) -> None:
        result = await _classify("I'm struggling with anxiety today")
        self.assertEqual("search_posts", result["intent"])
        self.assertEqual("emotional_support", result["use_case"])

    async def test_newly_diagnosed_message_goes_to_community_matching(self) -> None:
        result = await _classify("I was just diagnosed with diabetes and don't know where to start")
        self.assertEqual("find_community", result["intent"])

    async def test_educational_questions_still_use_the_education_rule(self) -> None:
        for message in (
            "What is HbA1c?",
            "What are the symptoms of PCOS?",
            "When should I see a doctor about thyroid problems?",
        ):
            with self.subTest(message=message):
                result = await _classify(message)
                self.assertEqual("health_education", result["intent"])
                self.assertIn("classify_intent_health_education_rule", result["steps"])

    async def test_show_me_discussions_is_a_search(self) -> None:
        result = await _classify("Show me discussions about anxiety")
        self.assertEqual("search_posts", result["intent"])
        self.assertIn("classify_intent_simple_search_rule", result["steps"])


class MissingSearchMemoryIsReservedForRealFollowUpsTests(unittest.IsolatedAsyncioTestCase):
    async def test_fresh_messages_that_name_a_condition_are_not_follow_ups(self) -> None:
        for message in (
            "Has anyone else dealt with thyroid hair fall?",
            "I was just diagnosed with diabetes and don't know where to start",
            "Has anyone dealt with joint pain in the morning?",
        ):
            with self.subTest(message=message):
                result = await _classify(message)
                self.assertNotEqual("missing_search_memory", result.get("follow_up_action"))

    async def test_references_to_earlier_results_without_memory_are_flagged(self) -> None:
        for message in (
            "summarize the top 3",
            "explain these results",
            "show more like that",
            "only in thyroid",
        ):
            with self.subTest(message=message):
                result = await _classify(message)
                self.assertEqual("missing_search_memory", result.get("follow_up_action"))
                self.assertEqual("unknown", result["intent"])


if __name__ == "__main__":
    unittest.main()
