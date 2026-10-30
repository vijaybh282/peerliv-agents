from __future__ import annotations

import asyncio
import unittest
from dataclasses import replace
from unittest.mock import patch

from app.config import settings
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeChunk, TrustedKnowledgeResult
from app.prototypes.trusted_knowledge.service import (
    TrustedKnowledgeValidationError,
    index_trusted_chunks,
    trusted_search_with_diagnostics,
)
from app.routers.semantic_posts import IndexTrustedKnowledgeRequest, index_all_trusted_knowledge


def _chunk(knowledge_id: str = "hba1c-basic", **overrides) -> TrustedKnowledgeChunk:
    values = dict(
        knowledge_id=knowledge_id,
        condition="diabetes",
        category="terminology",
        title="What HbA1c means",
        chunk_text="HbA1c is a blood test that reflects average blood sugar over time. Discuss results with a clinician.",
        source_name="MedlinePlus",
        source_url="https://medlineplus.gov/a1c.html",
        reviewed_at_utc="2026-06-01T00:00:00Z",
        refresh_due_at_utc="2099-01-01T00:00:00Z",
        review_status="approved",
        source_type="trusted_terminology",
        trust_level="trusted_education",
        allowed_answer_behavior="terminology_explanation",
    )
    values.update(overrides)
    return TrustedKnowledgeChunk(**values)


def _result(knowledge_id: str, score: float, **overrides) -> TrustedKnowledgeResult:
    return TrustedKnowledgeResult(**_chunk(knowledge_id, **overrides).__dict__, score=score)


class QuarantineTests(unittest.TestCase):
    def _index(self, chunks, **kwargs):
        with (
            patch("app.prototypes.trusted_knowledge.service.embed_documents", side_effect=lambda texts: [[0.1, 0.2]] * len(texts)),
            patch("app.prototypes.trusted_knowledge.service.ensure_collection"),
            patch("app.prototypes.trusted_knowledge.service.upsert_chunks", side_effect=lambda items, vectors, **kw: len(items)) as upsert,
        ):
            result = index_trusted_chunks(chunks, **kwargs)
        return result, upsert

    def test_by_default_one_bad_chunk_rejects_the_whole_call(self) -> None:
        with self.assertRaises(TrustedKnowledgeValidationError):
            index_trusted_chunks([_chunk("good"), _chunk("bad", source_name="")])

    def test_with_skip_invalid_the_good_chunks_are_indexed_and_the_bad_one_is_reported(self) -> None:
        result, upsert = self._index(
            [_chunk("good-1"), _chunk("bad", source_name=""), _chunk("good-2")], skip_invalid=True
        )

        self.assertEqual(2, result["indexed"])
        self.assertEqual(["good-1", "good-2"], [c.knowledge_id for c in upsert.call_args.args[0]])
        self.assertEqual({"bad"}, set(result["rejected"]))
        self.assertIn("missing_source_name", result["rejected"]["bad"])

    def test_with_skip_invalid_and_only_bad_chunks_nothing_is_indexed(self) -> None:
        result, upsert = self._index([_chunk("bad", review_status="draft")], skip_invalid=True)

        self.assertEqual(0, result["indexed"])
        self.assertEqual(0, result["vectorSize"])
        upsert.assert_not_called()


class IndexAllEndpointTests(unittest.TestCase):
    def _run(self, batches, index_results):
        pages = iter(batches)
        calls = []

        async def fetch(*, limit, offset):
            return next(pages, [])

        def fake_index(chunks, *, recreate_collection, skip_invalid):
            calls.append({"ids": [c.knowledge_id for c in chunks], "recreate": recreate_collection, "skip": skip_invalid})
            return index_results.pop(0)

        with (
            patch("app.routers.semantic_posts._validate_service_token"),
            patch("app.prototypes.trusted_knowledge.internal_api.fetch_indexable_trusted_chunks", fetch),
            patch("app.prototypes.trusted_knowledge.service.index_trusted_chunks", fake_index),
        ):
            response = asyncio.run(index_all_trusted_knowledge(IndexTrustedKnowledgeRequest(batch_size=2), "token"))
        return response, calls

    def test_a_bad_chunk_is_reported_and_does_not_fail_the_rebuild(self) -> None:
        response, calls = self._run(
            [[_chunk("a"), _chunk("b")], [_chunk("c")]],
            [
                {"collection": "c", "indexed": 1, "skipped": 1, "vectorSize": 2, "rejected": {"b": ["missing_source_name"]}},
                {"collection": "c", "indexed": 1, "skipped": 0, "vectorSize": 2, "rejected": {}},
            ],
        )

        self.assertEqual(2, response.total_indexed)
        self.assertEqual({"b": ["missing_source_name"]}, response.rejected)
        self.assertTrue(all(call["skip"] for call in calls))

    def test_the_collection_is_recreated_once_with_the_first_batch_that_has_something_to_index(self) -> None:
        response, calls = self._run(
            [[_chunk("bad-1"), _chunk("bad-2")], [_chunk("a"), _chunk("a2")], [_chunk("b"), _chunk("b2")]],
            [
                {"collection": "c", "indexed": 0, "skipped": 2, "vectorSize": 0, "rejected": {"bad-1": ["x"], "bad-2": ["x"]}},
                {"collection": "c", "indexed": 2, "skipped": 0, "vectorSize": 2, "rejected": {}},
                {"collection": "c", "indexed": 2, "skipped": 0, "vectorSize": 2, "rejected": {}},
            ],
        )

        self.assertEqual([True, True, False], [call["recreate"] for call in calls])
        self.assertEqual(4, response.total_indexed)


class SoftCategoryTests(unittest.TestCase):
    def _search(self, candidates, query="what does HbA1c mean", **kwargs):
        with (
            patch("app.prototypes.trusted_knowledge.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.trusted_knowledge.service.search_chunks", return_value=candidates) as search,
            patch.object(settings, "rag_trusted_min_score", kwargs.pop("floor", 0.30)),
        ):
            response = trusted_search_with_diagnostics(query=query, top_k=3, **kwargs)
        return response, search

    def test_inferred_categories_do_not_restrict_the_search(self) -> None:
        response, search = self._search([_result("a", 0.6)])

        self.assertEqual((), search.call_args.kwargs["categories"])
        self.assertIn("terminology", response.diagnostics.categories)

    def test_categories_named_by_the_caller_do_restrict_the_search(self) -> None:
        _, search = self._search([_result("a", 0.6)], categories=("red_flags",))

        self.assertEqual(("red_flags",), search.call_args.kwargs["categories"])

    def test_an_article_outside_the_inferred_category_can_still_be_returned(self) -> None:
        response, _ = self._search([_result("lifestyle", 0.70, category="lifestyle_context")])

        self.assertEqual(["lifestyle"], [item.knowledge_id for item in response.items])


class RelevanceFloorTests(unittest.TestCase):
    def test_articles_below_the_floor_are_dropped_and_counted(self) -> None:
        response, _ = SoftCategoryTests()._search([_result("close", 0.55), _result("far", 0.21)])

        self.assertEqual(["close"], [item.knowledge_id for item in response.items])
        self.assertEqual(1, response.diagnostics.below_threshold_count)
        self.assertEqual(0.30, response.diagnostics.min_score)
        self.assertEqual(1, response.diagnostics.to_dict()["belowThresholdCount"])

    def test_nothing_is_returned_when_every_article_is_below_the_floor(self) -> None:
        response, _ = SoftCategoryTests()._search([_result("far", 0.12)], query="best pizza in town")

        self.assertEqual([], response.items)

    def test_a_zero_floor_disables_the_gate(self) -> None:
        response, _ = SoftCategoryTests()._search([_result("far", 0.05)], floor=0.0)

        self.assertEqual(["far"], [item.knowledge_id for item in response.items])


class RerankTests(unittest.TestCase):
    def _order(self, candidates, query):
        response, _ = SoftCategoryTests()._search(candidates, query=query)
        return [item.knowledge_id for item in response.items]

    def test_a_clearly_closer_article_is_not_outranked_by_one_that_shares_more_words(self) -> None:
        close = _result("close", 0.70, title="Understanding long term blood glucose", chunk_text="Average glucose over months.")
        wordy = _result(
            "wordy", 0.40, title="HbA1c what does it mean",
            chunk_text="HbA1c what does it mean what does HbA1c mean in simple words",
        )

        self.assertEqual(["close", "wordy"], self._order([wordy, close], "what does HbA1c mean"))

    def test_the_condition_named_in_the_question_breaks_a_near_tie(self) -> None:
        diabetes = _result("diabetes", 0.50, condition="diabetes", title="Fatigue and blood sugar")
        thyroid = _result("thyroid", 0.52, condition="thyroid", title="Fatigue and thyroid levels")

        self.assertEqual(["diabetes", "thyroid"], self._order([thyroid, diabetes], "tired all the time with diabetes"))

    def test_no_condition_in_the_question_leaves_the_order_to_similarity(self) -> None:
        a = _result("a", 0.60, condition="diabetes")
        b = _result("b", 0.55, condition="thyroid")

        self.assertEqual(["a", "b"], self._order([b, a], "tired all the time"))


if __name__ == "__main__":
    unittest.main()


class MissingCollectionTests(unittest.TestCase):
    def _search_raising(self, exc: Exception):
        with (
            patch("app.prototypes.trusted_knowledge.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.trusted_knowledge.service.search_chunks", side_effect=exc),
        ):
            return trusted_search_with_diagnostics(query="what does hba1c mean", top_k=3)

    def test_a_collection_that_does_not_exist_yet_is_no_content_not_an_outage(self) -> None:
        class NotFound(Exception):
            status_code = 404

        response = self._search_raising(NotFound("Collection `peerliv_trusted_knowledge` doesn't exist!"))

        self.assertEqual([], response.items)
        self.assertIsNone(response.diagnostics.error_type)
        self.assertEqual("trusted_collection_missing", response.diagnostics.fallback_reason)

    def test_a_real_outage_is_still_reported_as_one(self) -> None:
        response = self._search_raising(ConnectionResetError("Connection reset by peer"))

        self.assertEqual("ConnectionResetError", response.diagnostics.error_type)

    def test_other_http_errors_are_still_outages(self) -> None:
        class ServerError(Exception):
            status_code = 503

        response = self._search_raising(ServerError("unavailable"))

        self.assertEqual("ServerError", response.diagnostics.error_type)
