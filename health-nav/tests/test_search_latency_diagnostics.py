import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.nodes.classify import classify_intent
from app.nodes.handlers import handle_intent
from app.nodes.safety import safety_check
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services.trace_persistence import persist_agent_trace, utc_now


class SearchLatencyDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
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


if __name__ == "__main__":
    unittest.main()
