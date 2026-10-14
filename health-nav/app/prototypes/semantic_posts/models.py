from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.prototypes.semantic_posts.plain_text import make_excerpt, normalize_text


@dataclass(frozen=True)
class IndexablePost:
    post_id: str
    title: str
    body: str
    excerpt: str
    community_id: str
    community_name: str
    category_id: int
    category_name: str
    tags: list[str]
    created_at: str
    status: str = "published"
    visibility: str = "public"
    moderation_status: str = "approved"
    is_deleted: bool = False
    # A short digest of the post's best active replies, supplied by the API only when asked for.
    reply_text: str = ""

    @classmethod
    def from_api(cls, value: dict[str, Any]) -> "IndexablePost":
        return cls(
            post_id=str(value.get("postId") or value.get("post_id") or ""),
            title=str(value.get("title") or ""),
            body=str(value.get("bodySummary") or value.get("body") or ""),
            excerpt=str(value.get("excerpt") or ""),
            community_id=str(value.get("communityId") or value.get("community_id") or ""),
            community_name=str(
                value.get("communityName") or value.get("community_name") or ""
            ),
            category_id=int(value.get("categoryId") or value.get("category_id") or 0),
            category_name=str(value.get("categoryName") or value.get("category_name") or ""),
            tags=[str(tag) for tag in value.get("tags", []) if str(tag).strip()],
            created_at=str(
                value.get("createdAtUtc")
                or value.get("createdAt")
                or value.get("created_at_utc")
                or value.get("created_at")
                or ""
            ),
            status=str(value.get("status") or "published").lower(),
            visibility=str(value.get("visibility") or "public").lower(),
            moderation_status=str(value.get("moderationStatus") or value.get("moderation_status") or "approved").lower(),
            is_deleted=bool(value.get("isDeleted") or value.get("is_deleted") or False),
            reply_text=str(value.get("replyText") or value.get("reply_text") or ""),
        )

    @property
    def payload(self) -> dict[str, Any]:
        return {
            "sourceType": "peer_post",
            "trustLevel": "peer_experience",
            "category": "peer_post",
            "allowedAnswerBehavior": "peer_support_only",
            "postId": self.post_id,
            "title": self.title,
            "excerpt": make_excerpt(self.excerpt or self.body),
            "communityId": self.community_id,
            "communityName": self.community_name,
            "tags": self.tags,
            "status": self.status,
            "visibility": self.visibility,
            "moderationStatus": self.moderation_status,
            "isDeleted": self.is_deleted,
            "createdAtUtc": self.created_at,
        }

    @property
    def is_searchable(self) -> bool:
        return (
            self.status == "published"
            and self.visibility == "public"
            and self.moderation_status == "approved"
            and not self.is_deleted
        )


@dataclass(frozen=True)
class SemanticPostResult:
    post_id: str
    title: str
    excerpt: str
    community_id: str
    community_name: str
    category_id: int | None
    category_name: str
    tags: list[str]
    created_at: str
    status: str
    visibility: str
    score: float
    source_type: str = "peer_post"
    trust_level: str = "peer_experience"
    category: str = "peer_post"
    allowed_answer_behavior: str = "peer_support_only"
    rerank_score: float = 0.0
    matched_terms: tuple[str, ...] = ()
    matched_strong_terms: tuple[str, ...] = ()
    matched_related_terms: tuple[str, ...] = ()
    negative_matches: tuple[str, ...] = ()
    community_match_type: str = ""
    relevance_score: int = 0
    relevance_label: str = ""
    relevance_reason: str = ""
    why_matched: str = ""

    @classmethod
    def from_qdrant(cls, payload: dict[str, Any], score: float) -> "SemanticPostResult":
        return cls(
            post_id=str(payload.get("postId") or ""),
            title=str(payload.get("title") or ""),
            # Points indexed before the excerpt was cleaned at write time can still hold raw HTML.
            excerpt=normalize_text(str(payload.get("excerpt") or "")),
            community_id=str(payload.get("communityId") or ""),
            community_name=str(payload.get("communityName") or ""),
            category_id=payload.get("categoryId"),
            category_name=str(payload.get("categoryName") or ""),
            tags=[str(tag) for tag in payload.get("tags", [])],
            created_at=str(payload.get("createdAtUtc") or payload.get("createdAt") or ""),
            status=str(payload.get("status") or ""),
            visibility=str(payload.get("visibility") or ""),
            score=float(score),
            source_type=str(payload.get("sourceType") or "peer_post"),
            trust_level=str(payload.get("trustLevel") or "peer_experience"),
            category=str(payload.get("category") or "peer_post"),
            allowed_answer_behavior=str(
                payload.get("allowedAnswerBehavior") or "peer_support_only"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "postId": self.post_id,
            "title": self.title,
            "excerpt": self.excerpt,
            "communityId": self.community_id,
            "communityName": self.community_name,
            "categoryId": self.category_id,
            "categoryName": self.category_name,
            "tags": self.tags,
            "status": self.status,
            "visibility": self.visibility,
            "createdAtUtc": self.created_at,
            "score": self.score,
            "sourceType": self.source_type,
            "trustLevel": self.trust_level,
            "category": self.category,
            "allowedAnswerBehavior": self.allowed_answer_behavior,
            "rerankScore": self.rerank_score,
            "matchedTerms": list(self.matched_terms),
            "matchedStrongTerms": list(self.matched_strong_terms),
            "matchedRelatedTerms": list(self.matched_related_terms),
            "negativeMatches": list(self.negative_matches),
            "communityMatchType": self.community_match_type,
            "relevanceScore": self.relevance_score,
            "relevanceLabel": self.relevance_label,
            "relevanceReason": self.relevance_reason,
            "whyMatched": self.why_matched,
        }
