import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.config import settings
from app.nodes.fetch_posts import fetch_unanswered_posts
from app.nodes.find_candidates import find_candidate_members
from app.schemas.state import EngagementState, UnansweredPost
from app.services.qdrant_store import search_member_profiles
from app.services.search_indexer import index_member_profile


class EngagementRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_unanswered_posts_come_from_mcp(self) -> None:
        payload = [
            {
                "postId": 7,
                "title": "Need peer support",
                "body": "Has anyone experienced this?",
                "communitySlug": "general-health",
                "communityName": "General Health",
                "authorHandle": "peer",
                "authorUserId": 11,
                "createdAt": "2026-10-29T10:00:00Z",
                "hoursOld": 50.0,
            }
        ]
        with patch(
            "app.nodes.fetch_posts.call_mcp_tool",
            new=AsyncMock(return_value=payload),
        ) as call_tool:
            result = await fetch_unanswered_posts(None)

        self.assertEqual(7, result["unanswered_posts"][0].post_id)
        call_tool.assert_awaited_once()
        self.assertEqual("get_unanswered_posts", call_tool.await_args.kwargs["tool_name"])

    async def test_candidate_members_are_ranked_by_qdrant(self) -> None:
        state = EngagementState(
            run_id="run-1",
            triggered_at="2026-10-31T00:00:00Z",
            current_post=UnansweredPost(
                postId=7,
                title="Living with fatigue",
                body="Looking for practical experiences",
                communitySlug="general-health",
                communityName="General Health",
                authorHandle="peer",
                authorUserId=11,
                createdAt="2026-10-29T10:00:00Z",
                hoursOld=50.0,
            ),
        )
        qdrant_results = [
            {
                "user_id": 22,
                "handle": "helper",
                "relevance_score": 0.83,
                "recent_post_titles": ["Managing fatigue"],
            }
        ]
        with (
            patch("app.nodes.find_candidates.embed_text", new=AsyncMock(return_value=[0.1, 0.2])),
            patch(
                "app.nodes.find_candidates.search_member_profiles",
                new=AsyncMock(return_value=qdrant_results),
            ) as search,
        ):
            result = await find_candidate_members(state)

        self.assertEqual(22, result["candidates"][0].user_id)
        self.assertEqual(0.83, result["candidates"][0].relevance_score)
        self.assertEqual(11, search.await_args.kwargs["excluded_user_id"])

    async def test_member_profile_upsert_writes_qdrant_payload(self) -> None:
        with (
            patch("app.services.search_indexer.embed_text", new=AsyncMock(return_value=[0.1, 0.2])),
            patch(
                "app.services.search_indexer.upsert_qdrant_member_profile",
                new=AsyncMock(),
            ) as upsert,
        ):
            result = await index_member_profile(
                22,
                "helper",
                [{"title": "Managing fatigue", "content": "My experience"}],
            )

        self.assertEqual("upserted", result["status"])
        self.assertEqual(settings.qdrant_member_profiles_collection, result["collection"])
        self.assertEqual(["Managing fatigue"], upsert.await_args.kwargs["recent_post_titles"])


class _MatchValue:
    def __init__(self, *, value):
        self.value = value


class _FieldCondition:
    def __init__(self, *, key, match):
        self.key = key
        self.match = match


class _Filter:
    def __init__(self, *, must_not):
        self.must_not = must_not


class QdrantStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_excludes_author_and_maps_payload(self) -> None:
        client = SimpleNamespace(
            collection_exists=AsyncMock(return_value=True),
            query_points=AsyncMock(
                return_value=SimpleNamespace(
                    points=[
                        SimpleNamespace(
                            id=22,
                            score=0.82,
                            payload={
                                "userId": 22,
                                "handle": "helper",
                                "recentPostTitles": ["Managing fatigue"],
                            },
                        )
                    ]
                )
            ),
        )
        models = SimpleNamespace(
            Filter=_Filter,
            FieldCondition=_FieldCondition,
            MatchValue=_MatchValue,
        )
        with (
            patch("app.services.qdrant_store.create_client", return_value=client),
            patch("app.services.qdrant_store._qdrant_imports", return_value=(None, models)),
        ):
            results = await search_member_profiles(
                query_vector=[0.1, 0.2],
                excluded_user_id=11,
                limit=10,
                score_threshold=0.65,
            )

        self.assertEqual(22, results[0]["user_id"])
        kwargs = client.query_points.await_args.kwargs
        self.assertEqual(0.65, kwargs["score_threshold"])
        self.assertEqual(11, kwargs["query_filter"].must_not[0].match.value)


if __name__ == "__main__":
    unittest.main()
