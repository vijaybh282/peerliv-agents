from __future__ import annotations

from app.config import settings
from app.schemas.state import CandidateMember, EngagementState
from app.services.embeddings import embed_text
from app.services.qdrant_store import search_member_profiles


async def find_candidate_members(state: EngagementState) -> dict:
    if not state.current_post:
        return {"candidates": []}

    post = state.current_post
    query_vector = await embed_text(f"{post.title} {post.body[:300]}")

    results = await search_member_profiles(
        query_vector=query_vector,
        excluded_user_id=post.author_user_id,
        limit=settings.qdrant_member_candidate_limit,
        score_threshold=settings.qdrant_member_match_score_threshold,
    )
    candidates = [CandidateMember.model_validate(result) for result in results]

    return {"candidates": candidates}
