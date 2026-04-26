import asyncio
import unittest
from unittest.mock import Mock, patch

from app.config import settings
from app.routers.semantic_posts import IndexPostsRequest, index_all_posts


class SemanticIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_collection = settings.qdrant_posts_collection
        settings.qdrant_posts_collection = "test_collection"

    def tearDown(self) -> None:
        settings.qdrant_posts_collection = self.original_collection

    def test_index_all_pages_until_last_batch(self):
        batches = [
            [object(), object()],
            [object()],
        ]

        async def fetch_indexable_posts(**kwargs):
            offset = kwargs["offset"]
            return batches[0] if offset == 0 else batches[1]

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
        ):
            response = asyncio.run(
                index_all_posts(
                    IndexPostsRequest(batch_size=2),
                    x_service_token=settings.service_token,
                )
            )

        self.assertEqual(3, response.total_indexed)
        self.assertEqual(2, response.batches)
        self.assertEqual("test_collection", response.collection)
        self.assertEqual([0, 2], [call.kwargs["offset"] for call in fetch_mock.call_args_list])
        self.assertEqual(
            [True, False],
            [call.kwargs["recreate_collection"] for call in index_posts.call_args_list],
        )

    def test_community_scoped_index_does_not_recreate_collection(self):
        async def fetch_indexable_posts(**kwargs):
            return [object()]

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


if __name__ == "__main__":
    unittest.main()
