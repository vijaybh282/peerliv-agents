import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.nodes.classify import classify_intent
from app.nodes.handlers import handle_intent
from app.nodes.safety import safety_check
from app.config import settings
from app.prototypes.semantic_posts import qdrant_store
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.services.llm import clear_embedding_llm_cache
from app.services.trace_persistence import persist_agent_trace, utc_now
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.service import (
    SemanticSearchDiagnostics,
    SemanticSearchResponse,
    semantic_search_posts_with_diagnostics,
)
from app.tools.community_tools import SearchPostsToolResult, normalize_post_search_query, search_posts


class SearchLatencyDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.original_use_hybrid_search = settings.use_hybrid_search
        self.original_hybrid_candidate_top_k = settings.hybrid_candidate_top_k
        self.original_hybrid_final_top_k = settings.hybrid_final_top_k
        self.original_semantic_final_top_k = settings.semantic_final_top_k
        self.original_hybrid_keyword_weight = settings.hybrid_search_keyword_weight
        self.original_hybrid_qdrant_weight = settings.hybrid_search_qdrant_weight
        clear_semantic_search_caches()
        clear_embedding_llm_cache()
        qdrant_store.create_client.cache_clear()
        qdrant_store.get_collection_vector_size.cache_clear()

    def tearDown(self) -> None:
        settings.use_hybrid_search = self.original_use_hybrid_search
        settings.hybrid_candidate_top_k = self.original_hybrid_candidate_top_k
        settings.hybrid_final_top_k = self.original_hybrid_final_top_k
        settings.semantic_final_top_k = self.original_semantic_final_top_k
        settings.hybrid_search_keyword_weight = self.original_hybrid_keyword_weight
        settings.hybrid_search_qdrant_weight = self.original_hybrid_qdrant_weight

    async def test_search_posts_about_hba1c_uses_fast_path(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hba1c"),
            trace_id="trace-123",
        )

        with patch("app.nodes.classify.get_llm") as get_llm:
            result = await classify_intent(state)

        self.assertEqual("search_posts", result["intent"])
        self.assertIn("classify_intent_simple_search_rule", result["steps"])
        self.assertIn("intent_classification", result["step_timings"])
        get_llm.assert_not_called()

    async def test_find_posts_from_people_uses_search_fast_path(self) -> None:
        state = AgentState(
            request=ChatRequest(
                userId="user-123",
                message="Find posts from people managing blood sugar spikes after meals",
            ),
            trace_id="trace-123",
        )

        with patch("app.nodes.classify.get_llm") as get_llm:
            result = await classify_intent(state)

        self.assertEqual("search_posts", result["intent"])
        self.assertIn("classify_intent_simple_search_rule", result["steps"])
        self.assertNotEqual("missing_search_memory", result.get("follow_up_action"))
        get_llm.assert_not_called()

    async def test_community_question_with_condition_uses_community_fast_path(self) -> None:
        state = AgentState(
            request=ChatRequest(
                userId="user-123",
                message="Which PeerLiv community should I join for PCOS and irregular periods?",
            ),
            trace_id="trace-123",
        )

        with patch("app.nodes.classify.get_llm") as get_llm:
            result = await classify_intent(state)

        self.assertEqual("find_community", result["intent"])
        self.assertIn("classify_intent_explicit_task_rule", result["steps"])
        get_llm.assert_not_called()

    async def test_simple_search_does_not_call_llm_formatter(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hba1c"),
            trace_id="trace-123",
            intent="search_posts",
        )

        with patch(
            "app.nodes.handlers.search_posts",
            new=AsyncMock(return_value="- HbA1c check: My blood sugar and diabetes follow-up notes (Diabetes)"),
        ):
            result = await handle_intent(state)

        self.assertNotIn("azure_openai", " ".join(result["tool_usage"]))
        self.assertIn("deterministicFormatting", result["search_debug"])
        self.assertEqual(1, result["search_debug"]["resultCount"])
        self.assertIn("mcp:search_community_posts", result["tool_timings"])

    async def test_tool_timing_captures_qdrant_diagnostics(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hair fall"),
            trace_id="trace-123",
            intent="search_posts",
        )
        search_result = SearchPostsToolResult(
            text="- Hair fall and PCOS: People shared what helped. (PCOS)",
            items=[
                {
                    "postId": "20",
                    "title": "Hair fall and PCOS",
                    "excerpt": "People shared what helped.",
                    "communityName": "PCOS",
                }
            ],
            timing={
                "toolName": "search_community_posts",
                "durationMs": 42,
                "status": "succeeded",
                "resultCount": 1,
                "searchMode": "qdrant_semantic",
                "metadata": {
                    "normalizedQuery": "hair fall hair loss hair shedding",
                    "embeddingMs": 5,
                    "qdrantSearchMs": 12,
                    "sqlHydrationMs": 0,
                    "sqlHydrationSkipped": True,
                    "sqlHydrationReason": "qdrant_payload_sufficient",
                    "cacheHit": False,
                    "fallbackUsed": False,
                    "fallbackReason": None,
                },
            },
            normalized_query="hair fall hair loss hair shedding",
            community_filter="pcos",
        )

        with patch("app.nodes.handlers.search_posts", new=AsyncMock(return_value=search_result)):
            result = await handle_intent(state)

        self.assertEqual(1, result["search_debug"]["resultCount"])
        self.assertEqual("qdrant_semantic", result["search_debug"]["searchMode"])
        self.assertEqual(5, result["search_debug"]["embeddingMs"])
        self.assertEqual(12, result["search_debug"]["qdrantSearchMs"])
        self.assertEqual(0, result["search_debug"]["sqlHydrationMs"])
        self.assertTrue(result["search_debug"]["sqlHydrationSkipped"])
        self.assertEqual("qdrant_payload_sufficient", result["search_debug"]["sqlHydrationReason"])
        self.assertFalse(result["search_debug"]["fallbackUsed"])
        self.assertEqual(1, result["tool_timing_details"][0]["resultCount"])

    async def test_search_posts_uses_qdrant_and_does_not_call_sql_api_on_success(self) -> None:
        settings.use_hybrid_search = False
        qdrant_response = SemanticSearchResponse(
            items=[
                SemanticPostResult(
                    post_id="20",
                    title="Hair fall and PCOS",
                    excerpt="People shared hair loss tips.",
                    community_id="pcos",
                    community_name="PCOS",
                    category_id=2,
                    category_name="PCOS",
                    tags=["hair fall"],
                    created_at="2026-06-01T00:00:00Z",
                    status="published",
                    visibility="public",
                    score=0.91,
                )
            ],
            diagnostics=SemanticSearchDiagnostics(
                embedding_ms=5,
                qdrant_search_ms=12,
                sql_hydration_ms=0,
                result_count=1,
                fallback_used=False,
                quality_label="good_result",
                matched_terms=("hair fall",),
            ),
        )

        with (
            patch(
                "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics",
                return_value=qdrant_response,
            ) as semantic_search,
            patch("app.prototypes.semantic_posts.internal_api.fetch_current_search") as sql_search,
        ):
            result = await search_posts("Search posts about hair fall", "pcos")

        semantic_search.assert_called_once()
        sql_search.assert_not_called()
        self.assertEqual(1, len(result.items))
        self.assertEqual("qdrant_semantic", result.timing["metadata"]["searchMode"])
        self.assertEqual("broad_topic_lookup", result.timing["metadata"]["queryType"])
        self.assertTrue(result.timing["metadata"]["sqlHydrationSkipped"])
        self.assertFalse(result.timing["metadata"]["fallbackUsed"])

    async def test_search_posts_uses_hybrid_for_broad_query_when_enabled(self) -> None:
        settings.use_hybrid_search = True
        settings.hybrid_candidate_top_k = 3
        settings.hybrid_final_top_k = 5
        qdrant_response = SemanticSearchResponse(
            items=[
                SemanticPostResult(
                    post_id="20",
                    title="PCOS meals",
                    excerpt="People discussed diet changes and insulin resistance.",
                    community_id="pcos",
                    community_name="PCOS",
                    category_id=2,
                    category_name="PCOS",
                    tags=["diet", "pcos"],
                    created_at="2026-06-01T00:00:00Z",
                    status="published",
                    visibility="public",
                    score=0.91,
                )
            ],
            diagnostics=SemanticSearchDiagnostics(
                search_mode="qdrant_semantic",
                qdrant_search_ms=10,
                result_count=1,
                quality_label="good_result",
            ),
        )
        keyword_results = [
            {
                "postId": "21",
                "title": "Diet for PCOS",
                "excerpt": "A peer shared food and meal routines.",
                "communityId": "pcos",
                "communityName": "PCOS",
                "status": "published",
                "visibility": "public",
                "moderationStatus": "approved",
            },
            {
                "postId": "22",
                "title": "Private PCOS post",
                "excerpt": "Should not be returned.",
                "communityId": "pcos",
                "communityName": "PCOS",
                "visibility": "private",
            },
        ]

        with (
            patch(
                "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics",
                return_value=qdrant_response,
            ) as semantic_search,
            patch(
                "app.prototypes.semantic_posts.internal_api.fetch_current_search",
                new=AsyncMock(return_value=keyword_results),
            ) as keyword_search,
        ):
            result = await search_posts("Search diets for PCOS", "pcos", trace_id="trace-1")

        semantic_search.assert_called_once()
        keyword_search.assert_awaited_once()
        self.assertEqual("hybrid", result.timing["metadata"]["searchMode"])
        self.assertEqual("broad_topic_lookup", result.timing["metadata"]["queryType"])
        self.assertEqual("diets for pcos", result.timing["metadata"]["normalizedQuery"])
        self.assertEqual(2, len(result.items))
        self.assertNotIn("22", {item["postId"] for item in result.items})
        self.assertEqual(1, result.timing["metadata"]["hybrid"]["semanticCandidateCount"])
        self.assertEqual(1, result.timing["metadata"]["hybrid"]["keywordCandidateCount"])

    async def test_search_posts_keeps_lived_experience_semantic_even_when_hybrid_enabled(self) -> None:
        settings.use_hybrid_search = True
        qdrant_response = SemanticSearchResponse(
            items=[],
            diagnostics=SemanticSearchDiagnostics(result_count=0),
        )

        with (
            patch(
                "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics",
                return_value=qdrant_response,
            ) as semantic_search,
            patch("app.prototypes.semantic_posts.internal_api.fetch_current_search") as keyword_search,
        ):
            result = await search_posts("people felt the same after metformin?", "diabetes")

        semantic_search.assert_called_once()
        keyword_search.assert_not_called()
        self.assertEqual("qdrant_semantic", result.timing["metadata"]["searchMode"])
        self.assertEqual("lived_experience_lookup", result.timing["metadata"]["queryType"])

    async def test_search_result_cache_skips_embedding_and_qdrant_on_repeat(self) -> None:
        qdrant_response = SemanticSearchResponse(
            items=[
                SemanticPostResult(
                    post_id="20",
                    title="Hair fall and PCOS",
                    excerpt="People shared hair loss tips.",
                    community_id="pcos",
                    community_name="PCOS",
                    category_id=2,
                    category_name="PCOS",
                    tags=["hair fall"],
                    created_at="2026-06-01T00:00:00Z",
                    status="published",
                    visibility="public",
                    score=0.91,
                )
            ],
            diagnostics=SemanticSearchDiagnostics(
                embedding_ms=5,
                embedding_cache_hit=False,
                embedding_cache_lookup_ms=1,
                embedding_provider_ms=4,
                qdrant_search_ms=12,
                qdrant_result_mapping_ms=1,
                qdrant_limit=5,
                qdrant_payload_fields=("postId", "title"),
                sql_hydration_ms=0,
                result_count=1,
                fallback_used=False,
                cache_hit=False,
                cache_lookup_ms=1,
                cache_key_version="v1",
                quality_label="good_result",
                matched_terms=("hair fall",),
            ),
        )

        with (
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]) as embed,
            patch(
                "app.prototypes.semantic_posts.service.search_posts",
                side_effect=[qdrant_response.items, AssertionError("should not run")],
            ) as search,
        ):
            first = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5)
            second = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5)

        self.assertEqual(1, first.diagnostics.result_count)
        self.assertTrue(second.diagnostics.cache_hit)
        self.assertEqual(0, second.diagnostics.embedding_ms)
        self.assertEqual(0, second.diagnostics.qdrant_search_ms)
        self.assertEqual(1, embed.call_count)
        self.assertEqual(1, search.call_count)

    async def test_embedding_cache_hits_on_repeated_query_with_different_topk(self) -> None:
        qdrant_result = SemanticPostResult(
            post_id="20",
            title="Hair fall and PCOS",
            excerpt="People shared hair loss tips.",
            community_id="pcos",
            community_name="PCOS",
            category_id=2,
            category_name="PCOS",
            tags=["hair fall"],
            created_at="2026-06-01T00:00:00Z",
            status="published",
            visibility="public",
            score=0.91,
        )

        with (
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]) as embed,
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=[qdrant_result]) as search,
        ):
            first = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5)
            second = semantic_search_posts_with_diagnostics(query="hair fall", top_k=10)

        self.assertEqual(1, embed.call_count)
        self.assertEqual(2, search.call_count)
        self.assertTrue(second.diagnostics.embedding_cache_hit)
        self.assertEqual(0, second.diagnostics.embedding_provider_ms)
        self.assertGreaterEqual(second.diagnostics.embedding_cache_lookup_ms, 0)

    async def _community_passed_to_semantic_search(self, community_id):
        settings.use_hybrid_search = False
        qdrant_response = SemanticSearchResponse(
            items=[],
            diagnostics=SemanticSearchDiagnostics(
                embedding_ms=1,
                qdrant_search_ms=2,
                sql_hydration_ms=0,
                result_count=0,
                fallback_used=False,
                quality_label="no_result",
            ),
        )

        with patch(
            "app.prototypes.semantic_posts.service.semantic_search_posts_with_diagnostics",
            return_value=qdrant_response,
        ) as semantic_search:
            await search_posts("Search posts about hair fall", community_id)

        return semantic_search.call_args.kwargs["community_id"]

    async def test_search_posts_searches_across_communities_only_when_none_is_given(self) -> None:
        # A caller that names no community searches every community. Before this was
        # "searches across communities" even for a scoped call, which contradicted the scope
        # comment in search_posts and had been failing.
        self.assertIsNone(await self._community_passed_to_semantic_search(None))

    async def test_search_posts_keeps_the_callers_community_scope(self) -> None:
        self.assertEqual("pcos", await self._community_passed_to_semantic_search("pcos"))

    async def test_search_query_normalization_removes_search_prefix(self) -> None:
        normalized = normalize_post_search_query("Search posts about hair fall")

        self.assertEqual("hair fall", normalized)

    async def test_reranker_promotes_relevant_result_over_unrelated_result(self) -> None:
        sleep_result = SemanticPostResult(
            post_id="30",
            title="I cannot sleep after a stressful day",
            excerpt="Bedtime and rest have been difficult.",
            community_id="mental-health",
            community_name="Mental Wellness",
            category_id=3,
            category_name="Mental Wellness",
            tags=["sleep"],
            created_at="2026-06-01T00:00:00Z",
            status="published",
            visibility="public",
            score=0.97,
        )
        hair_result = SemanticPostResult(
            post_id="31",
            title="Hair fall and PCOS",
            excerpt="Hair shedding and scalp irritation improved with treatment.",
            community_id="pcos",
            community_name="PCOS",
            category_id=2,
            category_name="PCOS",
            tags=["hair loss", "scalp"],
            created_at="2026-06-02T00:00:00Z",
            status="published",
            visibility="public",
            score=0.51,
        )

        # A 0.46 similarity gap is far larger than the default topic weight can overcome; this test
        # checks the topic re-ranking mechanism itself, so it uses the legacy dominant weight.
        with (
            patch.object(settings, "semantic_topic_rerank_weight", 1000.0),
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=[sleep_result, hair_result]),
        ):
            response = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5)

        self.assertEqual("31", response.items[0].post_id)
        self.assertEqual("good_result", response.diagnostics.quality_label)

    async def test_failed_semantic_search_returns_failure_message_not_no_results(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search hair fall posts"),
            trace_id="trace-123",
            intent="search_posts",
        )
        failed_result = SearchPostsToolResult(
            text="Search could not reach the semantic index right now. Please try again in a moment.",
            items=[],
            timing={
                "toolName": "search_community_posts",
                "durationMs": 42,
                "status": "failed",
                "resultCount": 0,
                "searchMode": "qdrant_semantic",
                "metadata": {
                    "searchMode": "qdrant_semantic",
                    "fallbackUsed": False,
                    "fallbackReason": "Bad Request",
                    "errorType": "UnexpectedResponse",
                    "sqlHydrationSkipped": True,
                },
            },
            normalized_query="hair fall",
            community_filter="general",
            status="failed",
        )

        with patch("app.nodes.handlers.search_posts", new=AsyncMock(return_value=failed_result)):
            result = await handle_intent(state)

        self.assertIn("semantic index", result["response_text"])
        self.assertNotIn("I could not find close matching peer discussions", result["response_text"])
        self.assertEqual("failed", result["search_debug"]["status"])

    async def test_step_timings_are_captured(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hba1c"),
            trace_id="trace-123",
        )

        result = safety_check(state)

        self.assertIn("safety_check", result["step_timings"])

    async def test_trace_persistence_failure_does_not_raise(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hba1c"),
            trace_id="trace-123",
            intent="search_posts",
            agent_name="SearchHandler",
            response_text="- HbA1c check: diabetes and blood sugar notes (Diabetes)",
            step_timings={"handler_execution": 1},
            tool_timings={"mcp:search_community_posts": 2},
        )
        response = Mock()
        response.raise_for_status.side_effect = RuntimeError("boom")
        client = AsyncMock()
        client.__aenter__.return_value.post.return_value = response

        with patch("app.services.trace_persistence.httpx.AsyncClient", return_value=client):
            await persist_agent_trace(
                request=state.request,
                trace_id=state.trace_id,
                started_at_utc=utc_now(),
                latency_ms=5,
                result=state,
            )

        payload = client.__aenter__.return_value.post.call_args.kwargs["json"]
        self.assertEqual(
            {"mcp:search_community_posts": 2},
            payload["traceMetadata"]["toolTimings"],
        )

    async def test_trace_persistence_prefers_detailed_tool_timings(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="search posts about hba1c"),
            trace_id="trace-123",
            intent="search_posts",
            agent_name="SearchHandler",
            response_text="- HbA1c check: diabetes and blood sugar notes (Diabetes)",
            step_timings={"handler_execution": 1},
            tool_timings={"mcp:search_community_posts": 2},
            tool_timing_details=[
                {
                    "toolName": "search_community_posts",
                    "durationMs": 2,
                    "status": "succeeded",
                    "resultCount": 1,
                    "metadata": {"searchMode": "qdrant_semantic"},
                }
            ],
        )
        response = Mock()
        response.raise_for_status.return_value = None
        client = AsyncMock()
        client.__aenter__.return_value.post.return_value = response

        with patch("app.services.trace_persistence.httpx.AsyncClient", return_value=client):
            await persist_agent_trace(
                request=state.request,
                trace_id=state.trace_id,
                started_at_utc=utc_now(),
                latency_ms=5,
                result=state,
            )

        payload = client.__aenter__.return_value.post.call_args.kwargs["json"]
        self.assertEqual(
            state.tool_timing_details,
            payload["traceMetadata"]["toolTimings"],
        )


if __name__ == "__main__":
    unittest.main()
