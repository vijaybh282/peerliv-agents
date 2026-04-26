import unittest

from app.schemas.chat import ChatRequest, ConversationTurnContext
from app.schemas.state import AgentState
from app.services.followups import resolve_follow_up
from app.services.mode_followups import (
    suggest_alternative_community,
    summarize_search_follow_up,
)


class FollowUpResolutionTests(unittest.TestCase):
    def test_search_show_more_uses_previous_search_intent(self):
        state = self._state(
            message="show more like that",
            previous_intent="search_posts",
            previous_message="Find posts about blood sugar spikes after meals",
            previous_response="I found some relevant peer discussions for you...",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("search_posts", resolution.intent)
        self.assertEqual("search_more", resolution.action)
        self.assertEqual("Find posts about blood sugar spikes after meals", resolution.effective_message)

    def test_search_category_refinement_extracts_community(self):
        state = self._state(
            message="search only in diabetes",
            previous_intent="search_posts",
            previous_message="Find posts about food and energy crashes",
            previous_response="I found some relevant peer discussions for you...",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("search_refine_community", resolution.action)
        self.assertEqual("diabetes", resolution.effective_community_id)

    def test_search_summary_routes_to_search_summary_action(self):
        state = self._state(
            message="summarize the top 3",
            previous_intent="search_posts",
            previous_message="Search discussions about blood sugar and diet",
            previous_response=(
                "I found some relevant peer discussions for you:\n\n"
                "- Post A: First excerpt (Diabetes)\n"
                "- Post B: Second excerpt (Diabetes)\n"
                "- Post C: Third excerpt (Diabetes)"
            ),
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("search_posts", resolution.intent)
        self.assertEqual("summarize_search_results", resolution.action)

    def test_rewrite_shorter_routes_to_rewrite_revision(self):
        state = self._state(
            message="make it shorter",
            previous_intent="rewrite_post",
            previous_message="Rewrite this post about thyroid test anxiety",
            previous_response="Here is a PeerLiv-ready draft:\n\nTitle: Looking for support\n\nBody:\n...",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("rewrite_post", resolution.intent)
        self.assertEqual("revise_rewrite", resolution.action)

    def test_community_why_routes_to_explanation(self):
        state = self._state(
            message="why this community?",
            previous_intent="find_community",
            previous_message="Which community fits PCOS symptoms?",
            previous_response="I think the best place to start is the PCOS community.",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("find_community", resolution.intent)
        self.assertEqual("explain_community", resolution.action)

    def test_community_other_suitable_routes_to_alternative(self):
        state = self._state(
            message="any other suitable community?",
            previous_intent="find_community",
            previous_message="I have thyroid issues and fatigue. Which community should I post in?",
            previous_response="I think the best place to start is the Thyroid community.",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("find_community", resolution.intent)
        self.assertEqual("alternate_community", resolution.action)

    def test_simplification_routes_to_clarification(self):
        state = self._state(
            message="say that more simply",
            previous_intent="search_posts",
            previous_message="Find posts about thyroid fatigue",
            previous_response="I found some relevant peer discussions for you...",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("simplify_response", resolution.action)

    def test_summarize_search_follow_up_uses_previous_results(self):
        context = ConversationTurnContext(
            traceId="trace-1",
            conversationId="test-conversation",
            userMessage="Search discussions about blood sugar and diet",
            assistantResponse=(
                "I found some relevant peer discussions for you:\n\n"
                "- Meal timing: People discussed dinner timing and glucose readings (Diabetes)\n"
                "- Breakfast swaps: A user compared oats, eggs, and walks after breakfast (Diabetes)\n"
                "- CGM anxiety: Someone described feeling overwhelmed by CGM spikes (Diabetes)\n"
                "- Protein snacks: People shared snack routines (Diabetes)"
            ),
            intent="search_posts",
            agentName="SearchHandler",
        )

        response = summarize_search_follow_up(context, "summarize the top 3")

        self.assertIn("top results", response)
        self.assertIn("1. Meal timing", response)
        self.assertIn("3. CGM anxiety", response)
        self.assertNotIn("Protein snacks", response)

    def test_alternative_community_does_not_repeat_primary_thyroid(self):
        context = ConversationTurnContext(
            traceId="trace-1",
            conversationId="test-conversation",
            userMessage="I have thyroid issues and fatigue. Which community should I post in?",
            assistantResponse="I think the best place to start is the Thyroid community.",
            intent="find_community",
            agentName="NavigationHandler",
        )

        response = suggest_alternative_community(context)

        self.assertIn("Another suitable community", response)
        self.assertNotIn("Another suitable community besides Thyroid is Thyroid", response)

    def _state(
        self,
        *,
        message: str,
        previous_intent: str,
        previous_message: str,
        previous_response: str,
    ) -> AgentState:
        request = ChatRequest(
            userId="test-user",
            message=message,
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage=previous_message,
                assistantResponse=previous_response,
                intent=previous_intent,
                agentName="TestHandler",
                steps=[],
                toolUsage=[],
            ),
        )
        return AgentState(
            request=request,
            trace_id="trace-2",
            effective_message=message,
            effective_community_id=None,
        )


if __name__ == "__main__":
    unittest.main()
