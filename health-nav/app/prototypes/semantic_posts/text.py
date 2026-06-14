from __future__ import annotations

import html
import re

from app.prototypes.semantic_posts.models import IndexablePost

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_EMBEDDING_TEXT_CHARS = 6000


def normalize_text(value: str) -> str:
    text = _HTML_TAG_RE.sub(" ", value or "")
    text = html.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def build_post_embedding_text(post: IndexablePost) -> str:
    parts = [
        f"Title: {normalize_text(post.title)}",
        f"Community: {normalize_text(post.community_name)}",
    ]

    if post.tags:
        parts.append(f"Tags: {', '.join(normalize_text(tag) for tag in post.tags)}")

    body = normalize_text(post.excerpt or post.body)
    if body:
        parts.append(f"Post: {body}")

    return "\n".join(parts)[:_MAX_EMBEDDING_TEXT_CHARS]
