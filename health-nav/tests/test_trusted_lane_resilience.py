from __future__ import annotations

import asyncio
import time
import unittest
from unittest.mock import AsyncMock, patch

from app.nodes.handlers import handle_intent
from app.prototypes.trusted_knowledge.service import (
    TrustedKnowledgeDiagnostics,
    TrustedKnowledgeSearchResponse,
    trusted_search_with_diagnostics,
)
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.tools.community_tools import SearchPostsToolResult

HANDLER_TRUSTED = "app.nodes.handlers.trusted_search_with_diagnostics"
HANDLER_PEER = "app.nodes.handlers.search_posts"


def _state() -> AgentState:
    return AgentState(
        request=ChatRequest(userId="user-1", message="What is HbA1c?"),
        trace_id="trace-1",
        intent="health_education",
    )


def _no_peers() -> AsyncMock:
    return AsyncMock(return_value=SearchPostsToolResult(text="No matching posts found."))


class TrustedSearchErrorHandlingTests(unittest.TestCase):
    def test_embedding_failure_is_captured_in_diagnostics_instead_of_raised(self) -> None:
        with patch(
            "app.prototypes.trusted_knowledge.service.embed_query",
            side_effect=RuntimeError("embedding deployment missing"),
        ):
            response = trusted_search_with_diagnostics(query="What is HbA1c?")

        self.assertEqual([], response.items)
        self.assertEqual("RuntimeError", response.diagnostics.error_type)
        self.assertIn("embedding deployment missing", response.diagnostics.fallback_reason)


class TrustedLaneUnavailableMessageTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_unavailable_trusted_lane_is_not_reported_as_missing_coverage(self) -> None:
        failed = TrustedKnowledgeSearchResponse(
            items=[],
            diagnostics=TrustedKnowledgeDiagnostics(
                error_type="ConnectError", fallback_reason="qdrant unreachable"
            ),
        )
        with patch(HANDLER_TRUSTED, return_value=failed), patch(HANDLER_PEER, new=_no_peers()):
            result = await handle_intent(_state())

        self.assertIn("could not reach the educational library", result["response_text"])
        self.assertNotIn("do not have an approved educational article", result["response_text"])
        trusted = result["rag_diagnostics"]["trustedRetrieval"]
        self.assertEqual("ConnectError", trusted["errorType"])
        self.assertEqual("qdrant unreachable", trusted["fallbackReason"])
        self.assertTrue(result["search_debug"]["trustedUnavailable"])

    async def test_genuinely_missing_coverage_keeps_the_original_message(self) -> None:
        empty = TrustedKnowledgeSearchResponse(items=[], diagnostics=TrustedKnowledgeDiagnostics())
        with patch(HANDLER_TRUSTED, return_value=empty), patch(HANDLER_PEER, new=_no_peers()):
            result = await handle_intent(_state())

        self.assertIn("do not have an approved educational article", result["response_text"])
        self.assertNotIn("could not reach the educational library", result["response_text"])
        self.assertFalse(result["search_debug"]["trustedUnavailable"])


class EventLoopStaysResponsiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_slow_trusted_search_does_not_block_the_event_loop(self) -> None:
        def slow_search(*args, **kwargs):
            time.sleep(0.3)  # stands in for the blocking embedding + Qdrant calls
            return TrustedKnowledgeSearchResponse(items=[], diagnostics=TrustedKnowledgeDiagnostics())

        ticks = 0
        running = True

        async def ticker() -> None:
            nonlocal ticks
            while running:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker_task = asyncio.create_task(ticker())
        with patch(HANDLER_TRUSTED, side_effect=slow_search), patch(HANDLER_PEER, new=_no_peers()):
            await handle_intent(_state())
        running = False
        await ticker_task

        # A blocked loop would have produced at most a tick or two during the 0.3s call.
        self.assertGreaterEqual(ticks, 10)


if __name__ == "__main__":
    unittest.main()
