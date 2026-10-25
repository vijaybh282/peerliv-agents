import asyncio
import unittest
from unittest.mock import Mock, patch

from app.config import settings
from app.prototypes.semantic_posts import qdrant_store
from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult
from app.prototypes.semantic_posts.service import (
    index_posts,
    semantic_search_posts_with_diagnostics,
    sync_post_event,
)
from app.services.llm import clear_embedding_llm_cache
from app.routers.semantic_posts import IndexPostsRequest, index_all_posts


class SemanticIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        # Destructive indexing needs a configured service token. Set one here instead of relying on
        # whatever the machine's .env happens to contain (CI has none).
        token_patch = patch.object(settings, "service_token", "test-service-token")
        token_patch.start()
        self.addCleanup(token_patch.stop)
        self.original_collection = settings.qdrant_posts_collection
        settings.qdrant_posts_collection = "test_collection"
        clear_semantic_search_caches()
        clear_embedding_llm_cache()
        qdrant_store.create_client.cache_clear()
        qdrant_store.get_collection_vector_size.cache_clear()

    def tearDown(self) -> None:
        settings.qdrant_posts_collection = self.original_collection

    def test_index_all_pages_until_last_batch(self):
        batches = [
            [_post("1"), _post("2")],
            [_post("3")],
        ]

        async def fetch_indexable_posts(**kwargs):
            return batches[0] if kwargs["after_post_id"] == 0 else batches[1]

        index_posts = Mock(
            side_effect=[
                {"collection": "test_collection", "indexed": 2},
                {"collection": "test_collection", "indexed": 1},
            ]
        )

        with (
            patch(
                "app.prototypes.semantic_posts.internal_api.fetch_indexable_posts",
                side_effect=fetch_indexable_posts,
            ) as fetch_mock,
            patch("app.prototypes.semantic_posts.service.index_posts", index_posts),
            patch("app.prototypes.semantic_posts.rebuild.finish_rebuild"),
            patch("app.prototypes.semantic_posts.rebuild.abandon_rebuild"),
        ):
            response = asyncio.run(
                index_all_posts(
                    IndexPostsRequest(batch_size=2),
                    x_service_token=settings.service_token,
                )
            )

        self.assertEqual(3, response.total_indexed)
        self.assertEqual(2, response.batches)
        # The rebuild is swapped in under the configured name, whatever collection it wrote to.
        self.assertEqual("test_collection", response.collection)
        self.assertEqual([0, 2], [call.kwargs["after_post_id"] for call in fetch_mock.call_args_list])
        self.assertEqual(
            [True, False],
            [call.kwargs["recreate_collection"] for call in index_posts.call_args_list],
        )

    def test_community_scoped_index_does_not_recreate_collection(self):
        async def fetch_indexable_posts(**kwargs):
            return [_post("7")]

        index_posts = Mock(return_value={"collection": "test_collection", "indexed": 1})

        with (
            patch(
                "app.prototypes.semantic_posts.internal_api.fetch_indexable_posts",
                side_effect=fetch_indexable_posts,
            ),
            patch("app.prototypes.semantic_posts.service.index_posts", index_posts),
        ):
            response = asyncio.run(
                index_all_posts(
                    IndexPostsRequest(community_id="thyroid", batch_size=500),
                    x_service_token=settings.service_token,
                )
            )

        self.assertEqual(1, response.total_indexed)
        self.assertFalse(index_posts.call_args.kwargs["recreate_collection"])

    def test_backfill_indexes_only_eligible_posts(self):
        posts = [
            _post("1", status="published", visibility="public"),
            _post("2", status="draft", visibility="public"),
            _post("3", status="published", visibility="private"),
        ]

        with (
            patch("app.prototypes.semantic_posts.service.embed_documents", return_value=[[0.1], [0.2]]) as embed,
            patch(
                "app.prototypes.semantic_posts.service.get_embedding_content_hashes",
                return_value={},
            ),
            patch("app.prototypes.semantic_posts.service.ensure_collection") as ensure,
            patch("app.prototypes.semantic_posts.service.upsert_posts", return_value=1) as upsert,
        ):
            result = index_posts(posts)

        self.assertEqual(1, result["indexed"])
        self.assertEqual(2, result["skipped"])
        self.assertEqual(1, len(embed.call_args.args[0]))
        ensure.assert_called_once()
        self.assertEqual(["1"], [post.post_id for post in upsert.call_args.args[0]])

    def test_unchanged_post_does_not_call_embedding_provider(self):
        post = _post("1", title="Already indexed")

        with (
            patch("app.prototypes.semantic_posts.service.sha256_hex", return_value="same-hash"),
            patch(
                "app.prototypes.semantic_posts.service.get_embedding_content_hashes",
                return_value={"1": "same-hash"},
            ),
            patch("app.prototypes.semantic_posts.service.embed_documents") as embed,
            patch("app.prototypes.semantic_posts.service.upsert_posts") as upsert,
        ):
            result = index_posts([post])

        self.assertEqual(0, result["indexed"])
        self.assertEqual(1, result["unchanged"])
        embed.assert_not_called()
        upsert.assert_not_called()

    def test_updated_post_sync_upserts_searchable_post(self):
        post = _post("10", title="Updated thyroid discussion")

        with patch(
            "app.prototypes.semantic_posts.service.index_posts",
            return_value={"collection": "test_collection", "indexed": 1, "skipped": 0},
        ) as index:
            result = sync_post_event("PostUpdated", post=post)

        self.assertEqual("upserted", result["action"])
        self.assertEqual("10", result["postId"])
        index.assert_called_once()

    def test_deleted_post_sync_deletes_from_qdrant(self):
        with patch(
            "app.prototypes.semantic_posts.service.delete_posts",
            return_value=1,
        ) as delete:
            result = sync_post_event("PostDeleted", post_id="11")

        self.assertEqual("deleted", result["action"])
        self.assertEqual(1, result["deleted"])
        delete.assert_called_once_with(["11"], collection_name=None)

    def test_ensure_collection_provisions_filter_indexes(self):
        client = Mock()
        client.collection_exists.return_value = True

        with (
            patch("app.prototypes.semantic_posts.qdrant_store.create_client", return_value=client),
            patch("app.prototypes.semantic_posts.qdrant_store._qdrant_imports") as imports,
        ):
            payload_schema_type = Mock(KEYWORD="keyword")
            payload_schema_type.BOOL = "bool"
            payload_schema_type.DATETIME = "datetime"
            imports.return_value = (Mock(), Mock(PayloadSchemaType=payload_schema_type))
            from app.prototypes.semantic_posts.qdrant_store import ensure_collection

            ensure_collection(vector_size=3, collection_name="test_collection")

        self.assertEqual(
            [
                ("test_collection", "sourceType", "keyword"),
                ("test_collection", "trustLevel", "keyword"),
                ("test_collection", "category", "keyword"),
                ("test_collection", "allowedAnswerBehavior", "keyword"),
                ("test_collection", "communityId", "keyword"),
                ("test_collection", "status", "keyword"),
                ("test_collection", "visibility", "keyword"),
                ("test_collection", "moderationStatus", "keyword"),
                ("test_collection", "isDeleted", "bool"),
                ("test_collection", "createdAtUtc", "datetime"),
            ],
            [
                (
                    call.kwargs["collection_name"],
                    call.kwargs["field_name"],
                    call.kwargs["field_schema"],
                )
                for call in client.create_payload_index.call_args_list
            ],
        )

    def test_create_client_is_reused(self):
        client = Mock()

        with (
            patch("app.prototypes.semantic_posts.qdrant_store._qdrant_imports") as imports,
        ):
            qdrant_client_cls = Mock(return_value=client)
            imports.return_value = (qdrant_client_cls, Mock())
            first = qdrant_store.create_client()
            second = qdrant_store.create_client()

        self.assertIs(first, second)
        self.assertEqual(1, qdrant_client_cls.call_count)

    def test_search_posts_requests_minimal_payload_fields(self):
        client = Mock()
        client.collection_exists.return_value = True
        client.search.return_value = []

        with (
            patch("app.prototypes.semantic_posts.qdrant_store.create_client", return_value=client),
            patch("app.prototypes.semantic_posts.qdrant_store.get_collection_vector_size", return_value=3),
            patch("app.prototypes.semantic_posts.qdrant_store._qdrant_imports") as imports,
        ):
            payload_schema_type = Mock(KEYWORD="keyword")
            payload_schema_type.BOOL = "bool"
            payload_schema_type.DATETIME = "datetime"
            imports.return_value = (
                Mock(),
                Mock(
                    FieldCondition=Mock(),
                    MatchValue=Mock(),
                    Filter=Mock(),
                    PayloadSchemaType=payload_schema_type,
                ),
            )
            from app.prototypes.semantic_posts.qdrant_store import search_posts

            search_posts(query_vector=[0.1, 0.2, 0.3], top_k=5, community_id=None)

        self.assertEqual(
            qdrant_store.QDRANT_PAYLOAD_FIELDS,
            client.search.call_args.kwargs["with_payload"],
        )

    def test_search_posts_provisions_filter_indexes_before_query(self):
        client = Mock()
        client.collection_exists.return_value = True
        client.search.return_value = []

        with (
            patch("app.prototypes.semantic_posts.qdrant_store.create_client", return_value=client),
            patch("app.prototypes.semantic_posts.qdrant_store.get_collection_vector_size", return_value=3),
            patch("app.prototypes.semantic_posts.qdrant_store._qdrant_imports") as imports,
        ):
            payload_schema_type = Mock(KEYWORD="keyword")
            payload_schema_type.BOOL = "bool"
            payload_schema_type.DATETIME = "datetime"
            imports.return_value = (
                Mock(),
                Mock(
                    FieldCondition=Mock(),
                    MatchValue=Mock(),
                    Filter=Mock(),
                    PayloadSchemaType=payload_schema_type,
                ),
            )
            from app.prototypes.semantic_posts.qdrant_store import search_posts

            search_posts(query_vector=[0.1, 0.2, 0.3], top_k=5, community_id="pcos")

        self.assertEqual(
            [
                "sourceType",
                "trustLevel",
                "category",
                "allowedAnswerBehavior",
                "communityId",
                "status",
                "visibility",
                "moderationStatus",
                "isDeleted",
                "createdAtUtc",
            ],
            [call.kwargs["field_name"] for call in client.create_payload_index.call_args_list],
        )

    def test_search_path_uses_qdrant_mode_and_payload_without_sql_hydration(self):
        qdrant_result = SemanticPostResult(
            post_id="20",
            title="Hair fall and PCOS",
            excerpt="People shared what helped with shedding.",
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
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=[qdrant_result]) as search,
        ):
            response = semantic_search_posts_with_diagnostics(
                query="pcos hair fall",
                top_k=5,
                community_id="pcos",
            )

        self.assertEqual("qdrant_semantic", response.diagnostics.search_mode)
        self.assertEqual(0, response.diagnostics.sql_hydration_ms)
        self.assertTrue(response.diagnostics.sql_hydration_skipped)
        self.assertEqual(1, response.diagnostics.result_count)
        self.assertEqual("20", response.items[0].post_id)
        self.assertEqual("pcos", response.diagnostics.detected_topic)
        self.assertEqual("PCOS", response.diagnostics.primary_community)
        self.assertIn("skin_hair_acne", response.diagnostics.secondary_topics)
        self.assertEqual("good_result", response.diagnostics.quality_label)
        self.assertGreaterEqual(response.diagnostics.quality_score, 6)
        self.assertTrue(response.diagnostics.result_evaluations)
        self.assertEqual("good_result", response.diagnostics.result_evaluations[0]["label"])
        self.assertGreaterEqual(response.items[0].relevance_score, 6)
        search.assert_called_once()

    def test_hair_fall_query_labels_hair_results_good(self):
        qdrant_result = SemanticPostResult(
            post_id="21",
            title="Hair fall after PCOS diagnosis",
            excerpt="Hair loss and scalp shedding came up for me.",
            community_id="pcos",
            community_name="PCOS",
            category_id=2,
            category_name="PCOS",
            tags=["hair fall", "hair loss"],
            created_at="2026-06-01T00:00:00Z",
            status="published",
            visibility="public",
            score=0.91,
        )

        with (
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=[qdrant_result]),
        ):
            response = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5, community_id="pcos")

        self.assertEqual("good_result", response.diagnostics.quality_label)
        self.assertIn("hair fall", response.diagnostics.matched_terms)

    def test_unrelated_result_is_labelled_false_positive(self):
        qdrant_result = SemanticPostResult(
            post_id="22",
            title="Cannot sleep without my phone",
            excerpt="My bedtime routine is a mess.",
            community_id="mental-health",
            community_name="Mental Wellness",
            category_id=3,
            category_name="Mental Wellness",
            tags=["sleep"],
            created_at="2026-06-01T00:00:00Z",
            status="published",
            visibility="public",
            score=0.2,
        )

        # This test is about how a weak, off-topic hit is labelled, so the relevance
        # floor (which would drop a 0.2 hit before labelling) is switched off here.
        with (
            patch.object(settings, "semantic_min_score", 0.0),
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=[qdrant_result]),
        ):
            response = semantic_search_posts_with_diagnostics(query="hair fall", top_k=5, community_id="pcos")

        self.assertEqual("false_positive", response.diagnostics.quality_label)

    def test_qdrant_failure_preserves_partial_diagnostics(self):
        with (
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2, 0.3]),
            patch(
                "app.prototypes.semantic_posts.service.search_posts",
                side_effect=ValueError("qdrant_vector_size_mismatch expected=1536 actual=3072"),
            ),
        ):
            with self.assertRaisesRegex(Exception, "qdrant_semantic_search_failed") as context:
                semantic_search_posts_with_diagnostics(query="hair fall", top_k=5, community_id="pcos")

        diagnostics = context.exception.diagnostics.to_dict()
        self.assertEqual("qdrant_semantic", diagnostics["searchMode"])
        self.assertEqual(3, diagnostics["queryVectorSize"])
        self.assertEqual("ValueError", diagnostics["errorType"])
        self.assertIn("qdrant_vector_size_mismatch", diagnostics["fallbackReason"])
        self.assertEqual(0, diagnostics["sqlHydrationMs"])
        self.assertTrue(diagnostics["sqlHydrationSkipped"])


def _post(
    post_id: str,
    *,
    title: str = "Published diabetes post",
    status: str = "published",
    visibility: str = "public",
) -> IndexablePost:
    return IndexablePost(
        post_id=post_id,
        title=title,
        body="Body summary",
        excerpt="Body summary",
        community_id="diabetes",
        community_name="Diabetes",
        category_id=1,
        category_name="Diabetes",
        tags=["hba1c"],
        created_at="2026-06-01T00:00:00Z",
        status=status,
        visibility=visibility,
    )


if __name__ == "__main__":
    unittest.main()
