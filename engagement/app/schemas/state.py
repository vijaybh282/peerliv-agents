from pydantic import BaseModel, Field


class UnansweredPost(BaseModel):
    post_id: int
    title: str
    body: str
    community_slug: str
    community_name: str
    author_handle: str
    author_user_id: int
    created_at: str
    hours_old: float


class CandidateMember(BaseModel):
    user_id: int
    handle: str
    relevance_score: float
    recent_post_titles: list[str] = Field(default_factory=list)


class NotificationResult(BaseModel):
    post_id: int
    user_id: int
    handle: str
    subject: str
    body: str
    sent: bool = False
    error: str | None = None


class EngagementState(BaseModel):
    run_id: str
    triggered_at: str

    unanswered_posts: list[UnansweredPost] = Field(default_factory=list)
    current_post: UnansweredPost | None = None
    candidates: list[CandidateMember] = Field(default_factory=list)
    filtered_candidates: list[CandidateMember] = Field(default_factory=list)
    notifications_sent: list[NotificationResult] = Field(default_factory=list)
    notifications_skipped: int = 0
    error: str | None = None
