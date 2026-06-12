from __future__ import annotations

from datetime import datetime, timedelta, timezone

from azure.core.credentials import AzureKeyCredential
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import QueryType

from app.config import settings
from app.schemas.state import UnansweredPost


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


async def fetch_unanswered_posts(state) -> dict:
    client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_posts_index,
        credential=AzureKeyCredential(settings.azure_search_api_key),
    )

    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(hours=settings.azure_search_unanswered_hours_old)).isoformat()

    async with client:
        results = await client.search(
            search_text="community posts needing answers",
            query_type=QueryType.SEMANTIC,
            semantic_configuration_name=settings.azure_search_semantic_configuration,
            filter=f"replyCount eq 0 and createdAt le '{cutoff}'",
            top=20,
            select=[
                "postId",
                "title",
                "body",
                "communitySlug",
                "authorUserId",
                "createdAt",
                "replyCount",
            ],
        )

        posts: list[UnansweredPost] = []
        async for result in results:
            created_at = str(result["createdAt"])
            posts.append(
                UnansweredPost(
                    post_id=result["postId"],
                    title=result["title"],
                    body=result["body"],
                    community_slug=result["communitySlug"],
                    community_name=str(result["communitySlug"]).replace("-", " ").title(),
                    author_handle="",
                    author_user_id=result["authorUserId"],
                    created_at=created_at,
                    hours_old=(now - _parse_datetime(created_at)).total_seconds() / 3600,
                )
            )

    return {"unanswered_posts": posts}
