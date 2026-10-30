from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from app.config import settings
from app.prototypes.semantic_posts import qdrant_store as posts_store
from app.prototypes.semantic_posts.models import IndexablePost
from app.prototypes.trusted_knowledge import qdrant_store as trusted_store


def _post(post_id: str = "1") -> IndexablePost:
    return IndexablePost(
        post_id=post_id,
        title="t",
        body="b",
        excerpt="e",
        community_id="pcos",
        community_name="PCOS",
        category_id=1,
        category_name="PCOS",
        tags=[],
        created_at="2026-06-01T00:00:00Z",
    )


def _collection_info(size: int) -> Mock:
    info = Mock()
    info.config.params.vectors = Mock(size=size)
    return info


class ClientTimeoutTests(unittest.TestCase):
    def setUp(self) -> None:
        posts_store.create_client.cache_clear()
        self.addCleanup(posts_store.create_client.cache_clear)

    def test_search_and_indexing_clients_use_different_timeouts(self) -> None:
        constructed = Mock(side_effect=lambda **kwargs: Mock(timeout=kwargs["timeout"]))
        with patch.object(posts_store, "_qdrant_imports", return_value=(constructed, Mock())):
            search_client = posts_store.create_client()
            indexing_client = posts_store.create_indexing_client()

        self.assertEqual(settings.qdrant_timeout_seconds, search_client.timeout)
        self.assertEqual(settings.qdrant_indexing_timeout_seconds, indexing_client.timeout)
        self.assertGreater(indexing_client.timeout, search_client.timeout)
        self.assertEqual(2, constructed.call_count)

    def test_each_client_is_built_once(self) -> None:
        constructed = Mock(side_effect=lambda **kwargs: Mock())
        with patch.object(posts_store, "_qdrant_imports", return_value=(constructed, Mock())):
            first = posts_store.create_indexing_client()
            second = posts_store.create_indexing_client()

        self.assertIs(first, second)
        self.assertEqual(1, constructed.call_count)

    def test_bulk_writes_use_the_indexing_client_and_search_does_not(self) -> None:
        requested_timeouts: list[float | None] = []

        def fake_create_client(timeout: float | None = None) -> Mock:
            requested_timeouts.append(timeout)
            client = Mock()
            client.collection_exists.return_value = True
            client.search.return_value = []
            return client

        with (
            patch.object(posts_store, "create_client", side_effect=fake_create_client),
            patch.object(posts_store, "_qdrant_imports", return_value=(Mock(), Mock())),
            patch.object(posts_store, "get_collection_vector_size", return_value=None),
        ):
            posts_store.upsert_posts([_post()], [[0.1, 0.2]], embedding_content_hashes=["h"])
            posts_store.search_posts(query_vector=[0.1, 0.2], top_k=5)

        self.assertEqual(settings.qdrant_indexing_timeout_seconds, requested_timeouts[0])
        self.assertIsNone(requested_timeouts[-1])


class RecreatedCollectionMetadataTests(unittest.TestCase):
    def _assert_size_refreshes_after_recreate(self, store, collection_name: str) -> None:
        client = Mock()
        client.collection_exists.return_value = True
        client.get_collection.return_value = _collection_info(3)
        client.get_aliases.return_value = Mock(aliases=[])  # a plain collection, not an alias
        store.get_collection_vector_size.cache_clear()

        with (
            patch.object(store, "create_client", return_value=client),
            patch.object(store, "create_indexing_client", return_value=client),
            patch.object(store, "_qdrant_imports", return_value=(Mock(), Mock())),
        ):
            self.assertEqual(3, store.get_collection_vector_size(collection_name))

            # The collection is recreated with a different embedding dimension.
            client.get_collection.return_value = _collection_info(5)
            self.assertEqual(3, store.get_collection_vector_size(collection_name))  # still cached

            store.ensure_collection(vector_size=5, collection_name=collection_name, recreate=True)

            self.assertEqual(5, store.get_collection_vector_size(collection_name))

    def test_posts_store_forgets_the_old_vector_size_when_the_collection_is_recreated(self) -> None:
        self._assert_size_refreshes_after_recreate(posts_store, "posts_test")

    def test_trusted_store_forgets_the_old_vector_size_when_the_collection_is_recreated(self) -> None:
        self._assert_size_refreshes_after_recreate(trusted_store, "trusted_test")

    def test_ensuring_an_existing_collection_keeps_the_cache(self) -> None:
        client = Mock()
        client.collection_exists.return_value = True
        client.get_collection.return_value = _collection_info(3)
        posts_store.get_collection_vector_size.cache_clear()

        with (
            patch.object(posts_store, "create_client", return_value=client),
            patch.object(posts_store, "create_indexing_client", return_value=client),
            patch.object(posts_store, "_qdrant_imports", return_value=(Mock(), Mock())),
        ):
            posts_store.get_collection_vector_size("posts_keep")
            posts_store.ensure_collection(vector_size=3, collection_name="posts_keep")
            posts_store.get_collection_vector_size("posts_keep")

        self.assertEqual(1, client.get_collection.call_count)


if __name__ == "__main__":
    unittest.main()
