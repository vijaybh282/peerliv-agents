from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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

    @classmethod
    def from_api(cls, value: dict[str, Any]) -> "IndexablePost":
        return cls(
            post_id=str(value.get("postId") or value.get("post_id") or ""),
            title=str(value.get("title") or ""),
            body=str(value.get("body") or ""),
            excerpt=str(value.get("excerpt") or ""),
            community_id=str(value.get("communityId") or value.get("community_id") or ""),
            community_name=str(
                value.get("communityName") or value.get("community_name") or ""
            ),
            category_id=int(value.get("categoryId") or value.get("category_id") or 0),
            category_name=str(value.get("categoryName") or value.get("category_name") or ""),
            tags=[str(tag) for tag in value.get("tags", []) if str(tag).strip()],
            created_at=str(value.get("createdAt") or value.get("created_at") or ""),
        )

    @property
    def payload(self) -> dict[str, Any]:
        return {
            "postId": self.post_id,
            "title": self.title,
            "excerpt": self.excerpt,
            "communityId": self.community_id,
            "communityName": self.community_name,
            "categoryId": self.category_id,
            "categoryName": self.category_name,
            "tags": self.tags,
            "createdAt": self.created_at,
        }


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
    score: float

    @classmethod
    def from_qdrant(cls, payload: dict[str, Any], score: float) -> "SemanticPostResult":
        return cls(
            post_id=str(payload.get("postId") or ""),
            title=str(payload.get("title") or ""),
            excerpt=str(payload.get("excerpt") or ""),
            community_id=str(payload.get("communityId") or ""),
            community_name=str(payload.get("communityName") or ""),
            category_id=payload.get("categoryId"),
            category_name=str(payload.get("categoryName") or ""),
            tags=[str(tag) for tag in payload.get("tags", [])],
            created_at=str(payload.get("createdAt") or ""),
            score=float(score),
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
            "createdAt": self.created_at,
            "score": self.score,
        }
