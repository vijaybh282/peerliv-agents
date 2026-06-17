from __future__ import annotations

from app.prototypes.semantic_posts.text import normalize_text
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeChunk

_MAX_EMBEDDING_TEXT_CHARS = 6000


def build_trusted_embedding_text(chunk: TrustedKnowledgeChunk) -> str:
    parts = [
        f"Title: {normalize_text(chunk.title)}",
        f"Category: {normalize_text(chunk.category)}",
        f"Condition: {normalize_text(chunk.condition)}",
        f"Source type: {normalize_text(chunk.source_type)}",
        f"Section: {normalize_text(chunk.title)}",
        f"Text: {normalize_text(chunk.chunk_text)}",
    ]
    return "\n".join(part for part in parts if part.strip())[:_MAX_EMBEDDING_TEXT_CHARS]
