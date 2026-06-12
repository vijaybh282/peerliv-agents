from __future__ import annotations

from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents.aio import SearchClient

from app.config import settings
from app.services.embeddings import embed_text


def _post_body(post: dict[str, Any]) -> str:
    return str(post.get("body") or post.get("content") or "")


def _post_title(post: dict[str, Any]) -> str:
    return str(post.get("title") or "")


def _post_id(post: dict[str, Any]) -> int:
    return int(post.get("postId") or post.get("post_id"))


async def index_posts(posts: list[dict[str, Any]]) -> None:
    if not posts:
        return

    client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_posts_index,
        credential=AzureKeyCredential(settings.azure_search_api_key),
    )

    documents = []
    for post in posts:
        title = _post_title(post)
        body = _post_body(post)
        post_id = _post_id(post)
        vector = await embed_text(f"{title} {body[:500]}")

        documents.append(
            {
                "id": str(post_id),
                "postId": post_id,
                "communitySlug": str(post.get("communitySlug") or post.get("community_slug") or ""),
                "authorUserId": int(post.get("authorUserId") or post.get("author_user_id")),
                "createdAt": str(post.get("createdAt") or post.get("created_at") or ""),
                "replyCount": int(post.get("replyCount") or post.get("reply_count") or 0),
                "title": title,
                "body": body[:2000],
                "contentVector": vector,
            }
        )

    async with client:
        await client.upload_documents(documents=documents)


async def index_member_profile(
    user_id: int,
    handle: str,
    recent_posts: list[dict[str, Any]],
) -> dict[str, Any]:
    if not recent_posts:
        return {
            "status": "skipped",
            "reason": "no_recent_posts",
            "user_id": user_id,
            "post_count": 0,
        }

    profile_text = " ".join(
        f"{_post_title(post)} {_post_body(post)[:200]}"
        for post in recent_posts[:10]
    )
    vector = await embed_text(profile_text)

    document = {
        "id": str(user_id),
        "userId": user_id,
        "handle": handle,
        "recentPostTitles": " | ".join(_post_title(post) for post in recent_posts[:5]),
        "postCount": len(recent_posts),
        "lastActiveAt": str(
            recent_posts[0].get("createdAt")
            or recent_posts[0].get("created_at")
            or ""
        ),
        "profileVector": vector,
    }

    client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_members_index,
        credential=AzureKeyCredential(settings.azure_search_api_key),
    )
    async with client:
        await client.upload_documents(documents=[document])

    return {
        "status": "upserted",
        "user_id": user_id,
        "handle": handle,
        "index": settings.azure_search_members_index,
        "post_count": len(recent_posts),
    }
