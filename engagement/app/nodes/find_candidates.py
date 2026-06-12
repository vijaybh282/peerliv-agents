from __future__ import annotations

from azure.core.credentials import AzureKeyCredential
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import VectorizedQuery

from app.config import settings
from app.schemas.state import CandidateMember, EngagementState
from app.services.embeddings import embed_text


async def find_candidate_members(state: EngagementState) -> dict:
    if not state.current_post:
        return {"candidates": []}

    post = state.current_post
    query_vector = await embed_text(f"{post.title} {post.body[:300]}")

    client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_members_index,
        credential=AzureKeyCredential(settings.azure_search_api_key),
    )

    vector_query = VectorizedQuery(
        vector=query_vector,
        k_nearest_neighbors=10,
        fields="profileVector",
    )

    async with client:
        results = await client.search(
            search_text=None,
            vector_queries=[vector_query],
            filter=f"userId ne {post.author_user_id}",
            select=["userId", "handle", "recentPostTitles", "postCount"],
            top=10,
        )

        candidates: list[CandidateMember] = []
        async for result in results:
            score = float(result.get("@search.score", 0))
            if score <= settings.azure_search_member_match_score_threshold:
                continue

            recent_titles = [
                title.strip()
                for title in str(result.get("recentPostTitles") or "").split("|")
                if title.strip()
            ]
            candidates.append(
                CandidateMember(
                    user_id=int(result["userId"]),
                    handle=str(result.get("handle") or "member"),
                    relevance_score=score,
                    recent_post_titles=recent_titles,
                )
            )

    return {"candidates": candidates}
