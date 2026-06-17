import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.config import settings
from app.nodes.classify import classify_intent
from app.nodes.handlers import handle_intent
from app.nodes.safety import safety_check
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeChunk, TrustedKnowledgeResult
from app.prototypes.trusted_knowledge.service import (
    TrustedKnowledgeSearchResponse,
    TrustedKnowledgeDiagnostics,
    TrustedKnowledgeValidationError,
    effective_peer_top_k,
    index_trusted_chunks,
)
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.tools.community_tools import SearchPostsToolResult


class TrustedKnowledgeValidationTests(unittest.TestCase):
    def test_approved_trusted_content_is_indexed(self) -> None:
        chunk = _trusted_chunk()
        with (
            patch("app.prototypes.trusted_knowledge.service.embed_documents", return_value=[[0.1, 0.2]]),
            patch("app.prototypes.trusted_knowledge.service.ensure_collection") as ensure,
            patch("app.prototypes.trusted_knowledge.service.upsert_chunks", return_value=1) as upsert,
        ):
            result = index_trusted_chunks([chunk], collection_name="trusted_test")

        self.assertEqual(1, result["indexed"])
        ensure.assert_called_once()
        self.assertEqual(["hba1c-basic"], [item.knowledge_id for item in upsert.call_args.args[0]])

    def test_draft_trusted_content_is_rejected(self) -> None:
        with self.assertRaises(TrustedKnowledgeValidationError) as context:
            index_trusted_chunks([_trusted_chunk(review_status="draft")])

        self.assertIn("review_not_approved", context.exception.rejected["hba1c-basic"])

    def test_expired_trusted_content_is_rejected(self) -> None:
        with self.assertRaises(TrustedKnowledgeValidationError) as context:
            index_trusted_chunks([_trusted_chunk(refresh_due_at_utc="2020-01-01T00:00:00Z")])

        self.assertIn("refresh_expired", context.exception.rejected["hba1c-basic"])

    def test_trusted_chunk_without_source_metadata_is_rejected(self) -> None:
        with self.assertRaises(TrustedKnowledgeValidationError) as context:
            index_trusted_chunks([_trusted_chunk(source_name="")])

        self.assertIn("missing_source_name", context.exception.rejected["hba1c-basic"])

    def test_prohibited_medical_advice_is_rejected(self) -> None:
        chunk = _trusted_chunk(chunk_text="You should start metformin 500 mg tonight.")
        with self.assertRaises(TrustedKnowledgeValidationError) as context:
            index_trusted_chunks([chunk])

        self.assertIn("prohibited_medical_advice", context.exception.rejected["hba1c-basic"])


class DualLaneRagFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_educational_query_routes_to_health_education(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="What is HbA1c?"),
            trace_id="trace-123",
        )

        result = await classify_intent(state)

        self.assertEqual("health_education", result["intent"])
        self.assertIn("classify_intent_health_education_rule", result["steps"])

    async def test_search_mode_educational_query_skips_trusted_content(self) -> None:
        request = ChatRequest(
            userId="user-123",
            message="What is HbA1c?",
            mode="search_posts",
        )
        classified = await classify_intent(AgentState(request=request, trace_id="trace-123"))
        state = AgentState(
            request=request,
            trace_id="trace-123",
            intent=classified["intent"],
            steps=classified["steps"],
        )
        peer = SearchPostsToolResult(
            text="- HbA1c appointment: People discussed doctor follow-up. (Diabetes)",
            items=[
                {
                    "postId": "p1",
                    "title": "HbA1c appointment",
                    "excerpt": "People discussed doctor follow-up.",
                    "communityName": "Diabetes",
                }
            ],
            normalized_query="hba1c",
        )

        with (
            patch(
                "app.nodes.handlers.trusted_search_with_diagnostics",
                side_effect=AssertionError("trusted content should not be checked in search mode"),
                create=True,
            ) as trusted_search,
            patch("app.nodes.handlers.search_posts", new=AsyncMock(return_value=peer)),
        ):
            result = await handle_intent(state)

        self.assertEqual("search_posts", classified["intent"])
        self.assertIn("classify_intent_request_mode", classified["steps"])
        trusted_search.assert_not_called()
        self.assertEqual("SearchHandler", result["agent_name"])
        self.assertNotIn("qdrant:trusted_knowledge", result["tool_usage"])

    async def test_dual_query_separates_trusted_and_peer_sections(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="What is HbA1c?"),
            trace_id="trace-123",
            intent="health_education",
        )
        trusted = TrustedKnowledgeSearchResponse(
            items=[
                _trusted_result(
                    why_matched="Matched terms: hba1c, blood sugar. Source is approved educational content."
                )
            ],
            diagnostics=TrustedKnowledgeDiagnostics(
                embedding_ms=4,
                qdrant_ms=8,
                candidate_count=1,
                final_count=1,
                categories=("terminology",),
            ),
        )
        peer = SearchPostsToolResult(
            text="- HbA1c appointment: People discussed doctor follow-up. (Diabetes) Why this matched: Matched terms: hba1c.",
            items=[
                {
                    "postId": "p1",
                    "title": "HbA1c appointment",
                    "excerpt": "People discussed doctor follow-up.",
                    "sourceType": "peer_post",
                    "trustLevel": "peer_experience",
                    "allowedAnswerBehavior": "peer_support_only",
                    "whyMatched": "Matched terms: hba1c.",
                }
            ],
            timing={
                "toolName": "search_community_posts",
                "durationMs": 5,
                "status": "succeeded",
                "resultCount": 1,
                "metadata": {"embeddingMs": 1, "qdrantSearchMs": 2, "qdrantLimit": 5},
            },
            normalized_query="hba1c",
        )

        with (
            patch("app.nodes.handlers.trusted_search_with_diagnostics", return_value=trusted),
            patch("app.nodes.handlers.search_posts", new=AsyncMock(return_value=peer)),
        ):
            result = await handle_intent(state)

        self.assertIn("General educational information", result["response_text"])
        self.assertIn("Related peer discussions", result["response_text"])
        self.assertIn("Important note", result["response_text"])
        self.assertEqual("dual_trusted_peer", result["rag_diagnostics"]["ragMode"])
        self.assertEqual(1, result["rag_diagnostics"]["sourceSeparation"]["trustedSourcesUsed"])
        self.assertFalse(result["rag_diagnostics"]["sourceSeparation"]["peerUsedAsMedicalAuthority"])

    async def test_no_trusted_content_returns_peer_only_warning(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="What is a rare unsupported term?"),
            trace_id="trace-123",
            intent="health_education",
        )
        trusted = TrustedKnowledgeSearchResponse(
            items=[],
            diagnostics=TrustedKnowledgeDiagnostics(candidate_count=0, final_count=0),
        )
        peer = SearchPostsToolResult(
            text="- Rare term discussion: People shared experiences. (General)",
            items=[{"postId": "p1", "title": "Rare term discussion"}],
            timing={"resultCount": 1, "metadata": {"qdrantLimit": 5}},
        )

        with (
            patch("app.nodes.handlers.trusted_search_with_diagnostics", return_value=trusted),
            patch("app.nodes.handlers.search_posts", new=AsyncMock(return_value=peer)),
        ):
            result = await handle_intent(state)

        self.assertIn("I do not have an approved educational article", result["response_text"])
        self.assertEqual("peer_search_only", result["rag_diagnostics"]["ragMode"])

    async def test_red_flag_query_uses_safety_route_and_skips_peer_posts(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="user-123", message="I have chest pain and sweating."),
            trace_id="trace-123",
        )
        safety = safety_check(state)
        classified = await classify_intent(AgentState(**{**state.model_dump(), **safety}))

        result = await handle_intent(AgentState(**{**state.model_dump(), **safety, **classified}))

        self.assertEqual("crisis_or_safety", classified["intent"])
        self.assertEqual("safety_route", result["rag_diagnostics"]["ragMode"])
        self.assertTrue(result["rag_diagnostics"]["safety"]["retrievalSkippedForSafety"])
        self.assertIn("Peer posts are not used for urgent guidance", result["response_text"])

    async def test_hard_budget_reduces_top_k_without_disabling_safety(self) -> None:
        original = settings.rag_hard_budget_exceeded
        try:
            settings.rag_hard_budget_exceeded = True
            self.assertEqual(3, effective_peer_top_k())
            state = AgentState(
                request=ChatRequest(userId="user-123", message="I cannot breathe."),
                trace_id="trace-123",
            )
            safety = safety_check(state)
            self.assertTrue(safety["safety_metadata"]["retrievalSkippedForSafety"])
        finally:
            settings.rag_hard_budget_exceeded = original


def _trusted_chunk(
    *,
    review_status: str = "approved",
    source_name: str = "MedlinePlus",
    refresh_due_at_utc: str = "2099-01-01T00:00:00Z",
    chunk_text: str = "HbA1c is a blood test that reflects average blood sugar over time. Discuss results with a qualified clinician.",
) -> TrustedKnowledgeChunk:
    return TrustedKnowledgeChunk(
        knowledge_id="hba1c-basic",
        condition="diabetes",
        category="terminology",
        title="What HbA1c means",
        chunk_text=chunk_text,
        source_name=source_name,
        source_url="https://medlineplus.gov/a1c.html",
        reviewed_at_utc="2026-06-01T00:00:00Z",
        refresh_due_at_utc=refresh_due_at_utc,
        review_status=review_status,
        source_type="trusted_terminology",
        trust_level="trusted_education",
        allowed_answer_behavior="terminology_explanation",
    )


def _trusted_result(*, why_matched: str = "") -> TrustedKnowledgeResult:
    chunk = _trusted_chunk()
    return TrustedKnowledgeResult(
        **chunk.__dict__,
        score=0.91,
        rerank_score=8.91,
        matched_terms=("hba1c", "blood", "sugar"),
        why_matched=why_matched,
    )


if __name__ == "__main__":
    unittest.main()
