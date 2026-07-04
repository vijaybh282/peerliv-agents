import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from unittest.mock import AsyncMock

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from app.graph.workflow import run_workflow
from app.main import _response_recent_context
from app.nodes.classify import classify_intent
from app.schemas.chat import (
    ChatRequest,
    ConversationTurnContext,
    SearchConversationContext,
    SearchResultContext,
    StructuredConversationContext,
)
from app.schemas.state import AgentState
from app.services.followups import resolve_follow_up
from app.services.mode_followups import (
    suggest_alternative_community,
    summarize_search_follow_up,
)
from app.tools.community_tools import SearchPostsToolResult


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

    def test_search_category_refinement_uses_canonical_skin_acne_slug(self):
        state = self._state(
            message="skin care",
            previous_intent="search_posts",
            previous_message="Find posts about skin irritation",
            previous_response="I found some relevant peer discussions for you...",
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("search_refine_community", resolution.action)
        self.assertEqual("skin-acne", resolution.effective_community_id)

    def test_search_category_refinement_uses_structured_previous_query(self):
        request = ChatRequest(
            userId="test-user",
            message="search only in diabetes",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Find posts about food and energy crashes",
                assistantResponse="I found some relevant peer discussions for you...",
                intent="search_posts",
                agentName="SearchHandler",
                structuredContext=StructuredConversationContext(
                    search=SearchConversationContext(
                        lastQuery="food and energy crashes",
                        communityId=None,
                        resultCount=1,
                        results=[
                            SearchResultContext(
                                title="Energy after meals",
                                excerpt="People discussed fatigue after lunch.",
                                communityName="Diabetes",
                            )
                        ],
                    )
                ),
            ),
        )
        state = AgentState(
            request=request,
            trace_id="trace-2",
            effective_message=request.message,
            effective_community_id=None,
        )

        resolution = resolve_follow_up(state)

        self.assertIsNotNone(resolution)
        self.assertEqual("search_refine_community", resolution.action)
        self.assertEqual("food and energy crashes", resolution.effective_message)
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


class GuidedModeClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_community_mode_overrides_previous_search_context_for_one_word_condition(self):
        request = ChatRequest(
            userId="test-user",
            message="Find the right community for: acne",
            mode="find_community",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Search posts about acne",
                assistantResponse="I found peer discussions.",
                intent="search_posts",
                agentName="SearchHandler",
                steps=[],
                toolUsage=[],
                startedAtUtc=datetime.now(timezone.utc),
            ),
        )
        state = AgentState(
            request=request,
            trace_id="trace-2",
            effective_message=request.message,
            effective_community_id=None,
        )

        result = await classify_intent(state)

        self.assertEqual("find_community", result["intent"])
        self.assertIn("classify_intent_request_mode", result["steps"])


class FollowUpWorkflowMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_follow_up_summary_works_with_recent_context(self):
        request = ChatRequest(
            userId="test-user",
            message="summarize the top 3",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Search discussions about blood sugar and diet",
                assistantResponse="I found results.",
                intent="search_posts",
                agentName="SearchHandler",
                structuredContext=StructuredConversationContext(
                    search=SearchConversationContext(
                        lastQuery="blood sugar and diet",
                        communityId="diabetes",
                        resultCount=3,
                        results=[
                            SearchResultContext(title="Meal timing", excerpt="Dinner timing and glucose readings.", communityName="Diabetes"),
                            SearchResultContext(title="Breakfast swaps", excerpt="Oats, eggs, and walks after breakfast.", communityName="Diabetes"),
                            SearchResultContext(title="CGM anxiety", excerpt="Feeling overwhelmed by CGM spikes.", communityName="Diabetes"),
                        ],
                    )
                ),
            ),
        )

        result = await run_workflow(request, trace_id="trace-2")

        self.assertEqual("summarize_search_results", result.follow_up_action)
        self.assertTrue(result.memory_loaded)
        self.assertEqual("client", result.memory_source)
        self.assertEqual("search_posts", result.previous_intent)
        self.assertEqual("trace-1", result.previous_trace_id)
        self.assertTrue(result.follow_up_resolved_from_memory)
        self.assertIn("1. Meal timing", result.response_text)
        self.assertIn("3. CGM anxiety", result.response_text)

    async def test_follow_up_summary_fallback_when_recent_context_missing(self):
        request = ChatRequest(
            userId="test-user",
            message="summarize the top 3",
            conversationId="test-conversation",
        )

        result = await run_workflow(request, trace_id="trace-2")

        self.assertEqual("missing_search_memory", result.follow_up_action)
        self.assertFalse(result.memory_loaded)
        self.assertEqual("none", result.memory_source)
        self.assertFalse(result.follow_up_resolved_from_memory)
        self.assertIn(
            "I do not have previous search results in this conversation to summarize. Please run a search first.",
            result.response_text,
        )

    async def test_search_summary_more_explain_chain_carries_context(self):
        first_results = (
            "- Meal timing: Dinner timing and glucose readings (Diabetes)\n"
            "- Breakfast swaps: Oats, eggs, and walks after breakfast (Diabetes)\n"
            "- CGM anxiety: Feeling overwhelmed by CGM spikes (Diabetes)"
        )
        more_results = (
            "- Protein snacks: Snack routines and glucose changes (Diabetes)\n"
            "- Walking after meals: People compared short walks after dinner (Diabetes)"
        )

        with patch("app.nodes.handlers.search_posts", side_effect=[first_results, more_results]):
            first = await run_workflow(
                ChatRequest(
                    userId="test-user",
                    message="find posts about blood sugar after meals",
                    conversationId="test-conversation",
                ),
                trace_id="trace-1",
            )
            first_context = _response_recent_context(first, datetime.now(timezone.utc))
            first_context["origin"] = "client"

            summary = await run_workflow(
                ChatRequest(
                    userId="test-user",
                    message="summarize the top 3",
                    conversationId="test-conversation",
                    recentContext=ConversationTurnContext(**first_context),
                ),
                trace_id="trace-2",
            )
            summary_context = _response_recent_context(summary, datetime.now(timezone.utc))
            summary_context["origin"] = "client"

            more = await run_workflow(
                ChatRequest(
                    userId="test-user",
                    message="show more like these",
                    conversationId="test-conversation",
                    recentContext=ConversationTurnContext(**summary_context),
                ),
                trace_id="trace-3",
            )
            more_context = _response_recent_context(more, datetime.now(timezone.utc))
            more_context["origin"] = "client"

            explanation = await run_workflow(
                ChatRequest(
                    userId="test-user",
                    message="explain these results",
                    conversationId="test-conversation",
                    recentContext=ConversationTurnContext(**more_context),
                ),
                trace_id="trace-4",
            )
            explanation_context = _response_recent_context(explanation, datetime.now(timezone.utc))

        self.assertTrue(first.search_context_refreshed)
        self.assertFalse(summary.search_context_refreshed)
        self.assertTrue(more.search_context_refreshed)
        self.assertFalse(explanation.search_context_refreshed)
        self.assertTrue(first.context_carried_forward)
        self.assertTrue(summary.context_carried_forward)
        self.assertTrue(more.context_carried_forward)
        self.assertTrue(explanation.context_carried_forward)
        self.assertTrue(summary.follow_up_resolved_from_memory)
        self.assertTrue(more.follow_up_resolved_from_memory)
        self.assertTrue(explanation.follow_up_resolved_from_memory)
        self.assertEqual("Meal timing", summary_context["structuredContext"]["search"]["results"][0]["title"])
        self.assertEqual("Protein snacks", more_context["structuredContext"]["search"]["results"][0]["title"])
        self.assertEqual("Protein snacks", explanation_context["structuredContext"]["search"]["results"][0]["title"])

    async def test_pass_through_turn_emits_unchanged_search_context(self):
        request = ChatRequest(
            userId="test-user",
            message="why this community?",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Which community fits blood sugar questions?",
                assistantResponse="I think the best place to start is the Diabetes community.",
                previousIntent="find_community",
                intent="find_community",
                agentName="NavigationHandler",
                origin="client",
                structuredContext=StructuredConversationContext(
                    search=SearchConversationContext(
                        lastQuery="blood sugar after meals",
                        communityId="diabetes",
                        communityName="Diabetes",
                        resultCount=1,
                        results=[
                            SearchResultContext(
                                postId="post-1",
                                title="Meal timing",
                                excerpt="Dinner timing and glucose readings.",
                                communityName="Diabetes",
                            )
                        ],
                    )
                ),
            ),
        )

        result = await run_workflow(request, trace_id="trace-2")
        response_context = _response_recent_context(result, datetime.now(timezone.utc))

        self.assertFalse(result.search_context_refreshed)
        self.assertTrue(result.context_carried_forward)
        self.assertEqual(
            "Meal timing",
            response_context["structuredContext"]["search"]["results"][0]["title"],
        )

    async def test_search_refine_community_runs_authorized_search_path(self):
        search_mock = AsyncMock(
            return_value="- Diabetes meals: People discussed fatigue after meals (Diabetes)"
        )
        request = ChatRequest(
            userId="test-user",
            message="search only in diabetes",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Find posts about food and energy crashes",
                assistantResponse="I found some relevant peer discussions for you.",
                previousIntent="search_posts",
                intent="search_posts",
                agentName="SearchHandler",
                origin="client",
                structuredContext=StructuredConversationContext(
                    search=SearchConversationContext(
                        lastQuery="food and energy crashes",
                        communityId=None,
                        resultCount=1,
                        results=[
                            SearchResultContext(
                                title="Energy after meals",
                                excerpt="People discussed fatigue after lunch.",
                                communityName="Diabetes",
                            )
                        ],
                    )
                ),
            ),
        )

        with patch("app.nodes.handlers.search_posts", search_mock):
            result = await run_workflow(request, trace_id="trace-2")

        search_mock.assert_awaited_once()
        args, kwargs = search_mock.await_args
        self.assertEqual("food and energy crashes", args[0])
        self.assertEqual("diabetes", args[1])
        self.assertEqual("search_refine_community", result.follow_up_action)
        self.assertTrue(result.search_context_refreshed)

    async def test_search_more_excludes_previous_results_and_carries_deduped_context(self):
        search_mock = AsyncMock(
            return_value=SearchPostsToolResult(
                text="- Breakfast swaps: Oats, eggs, and walks after breakfast. (Diabetes)",
                items=[
                    {
                        "postId": "post-2",
                        "title": "Breakfast swaps",
                        "excerpt": "Oats, eggs, and walks after breakfast.",
                        "communityName": "Diabetes",
                    }
                ],
                timing={
                    "toolName": "search_community_posts",
                    "durationMs": 1,
                    "status": "succeeded",
                    "resultCount": 1,
                    "metadata": {
                        "normalizedQuery": "blood sugar after meals",
                        "excludedPostIds": ["post-1"],
                        "excludedResultCount": 1,
                    },
                },
                normalized_query="blood sugar after meals",
            )
        )
        request = ChatRequest(
            userId="test-user",
            message="show more like these",
            conversationId="test-conversation",
            recentContext=ConversationTurnContext(
                traceId="trace-1",
                conversationId="test-conversation",
                userMessage="Find posts about blood sugar after meals",
                assistantResponse="I found related peer discussions.",
                previousIntent="search_posts",
                intent="search_posts",
                agentName="SearchHandler",
                origin="client",
                structuredContext=StructuredConversationContext(
                    search=SearchConversationContext(
                        lastQuery="blood sugar after meals",
                        communityId=None,
                        resultCount=1,
                        results=[
                            SearchResultContext(
                                postId="post-1",
                                title="Meal timing",
                                excerpt="Dinner timing and glucose readings.",
                                communityName="Diabetes",
                            )
                        ],
                    )
                ),
            ),
        )

        with patch("app.nodes.handlers.search_posts", search_mock):
            result = await run_workflow(request, trace_id="trace-2")

        response_context = _response_recent_context(result, datetime.now(timezone.utc))
        args, kwargs = search_mock.await_args

        self.assertEqual("search_more", result.follow_up_action)
        self.assertEqual("blood sugar after meals", args[0])
        self.assertEqual(["post-1"], kwargs["exclude_post_ids"])
        carried_results = response_context["structuredContext"]["search"]["results"]
        self.assertEqual(["post-2", "post-1"], [item["postId"] for item in carried_results])
        self.assertEqual(1, result.search_debug["excludedResultCount"])


if __name__ == "__main__":
    unittest.main()
