import asyncio

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import FieldCondition, Filter, MatchValue, PayloadSchemaType

from app.config import settings
from app.schemas.state import CandidateMember, EngagementState
from app.services.embeddings import embed_query


async def find_candidate_members(state: EngagementState) -> dict:
    if not state.current_post:
        return {"candidates": []}

    post = state.current_post
    query_text = f"{post.title} {post.body[:300]}"
    embedding = await asyncio.to_thread(embed_query, query_text)

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )

    def _query_candidates():
        return client.query_points(
            collection_name=settings.qdrant_member_profiles_collection,
            query=embedding,
            query_filter=Filter(
                must_not=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value=post.author_user_id),
                    )
                ]
            ),
            limit=10,
            with_payload=True,
            score_threshold=settings.qdrant_member_match_score_threshold,
        )

    try:
        response = _query_candidates()
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            return {"candidates": []}
        if exc.status_code == 400 and "index required" in str(exc).lower() and "user_id" in str(exc):
            client.create_payload_index(
                collection_name=settings.qdrant_member_profiles_collection,
                field_name="user_id",
                field_schema=PayloadSchemaType.INTEGER,
            )
            response = _query_candidates()
        else:
            raise

    candidates: list[CandidateMember] = []
    for result in response.points:
        payload = result.payload or {}
        candidates.append(
            CandidateMember(
                user_id=int(payload["user_id"]),
                handle=str(payload.get("handle") or "member"),
                relevance_score=float(result.score),
                recent_post_titles=[],
            )
        )

    return {"candidates": candidates}
