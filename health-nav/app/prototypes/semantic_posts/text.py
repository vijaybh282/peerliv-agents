from __future__ import annotations

from app.prototypes.semantic_posts.models import IndexablePost
from app.prototypes.semantic_posts.plain_text import normalize_text

__all__ = ["build_post_embedding_text", "normalize_text"]

_MAX_EMBEDDING_TEXT_CHARS = 6000


def build_post_embedding_text(post: IndexablePost) -> str:
    """One vector per post: title, community, tags and the whole body the API sent.

    The body is preferred over the excerpt. The excerpt is only the opening of the post, so
    embedding it alone would leave the rest of the post unsearchable.
    """
    parts = [
        f"Title: {normalize_text(post.title)}",
        f"Community: {normalize_text(post.community_name)}",
    ]

    if post.tags:
        parts.append(f"Tags: {', '.join(normalize_text(tag) for tag in post.tags)}")

    body = normalize_text(post.body or post.excerpt)
    if body:
        parts.append(f"Post: {body}")

    return "\n".join(parts)[:_MAX_EMBEDDING_TEXT_CHARS]
