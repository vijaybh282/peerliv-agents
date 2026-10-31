from __future__ import annotations

from typing import Any

from app.config import settings
from app.services.embeddings import embed_text
from app.services.qdrant_store import upsert_member_profile as upsert_qdrant_member_profile


def _post_title(post: dict[str, Any]) -> str:
    return str(post.get("title") or "")


def _post_body(post: dict[str, Any]) -> str:
    return str(post.get("body") or post.get("content") or "")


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

    recent_titles = [_post_title(post) for post in recent_posts[:5] if _post_title(post)]
    await upsert_qdrant_member_profile(
        user_id=user_id,
        handle=handle,
        recent_post_titles=recent_titles,
        post_count=len(recent_posts),
        last_active_at=str(
            recent_posts[0].get("createdAt") or recent_posts[0].get("created_at") or ""
        ),
        vector=vector,
    )

    return {
        "status": "upserted",
        "user_id": user_id,
        "handle": handle,
        "collection": settings.qdrant_member_profiles_collection,
        "post_count": len(recent_posts),
    }
