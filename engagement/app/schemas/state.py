from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class UnansweredPost(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    post_id: int = Field(validation_alias=AliasChoices("post_id", "postId"))
    title: str
    body: str = Field(validation_alias=AliasChoices("body", "content"))
    community_slug: str = Field(
        validation_alias=AliasChoices("community_slug", "communitySlug", "communityId")
    )
    community_name: str = Field(validation_alias=AliasChoices("community_name", "communityName"))
    author_handle: str = Field(validation_alias=AliasChoices("author_handle", "authorHandle"))
    author_user_id: int = Field(validation_alias=AliasChoices("author_user_id", "authorUserId"))
    created_at: str = Field(validation_alias=AliasChoices("created_at", "createdAt"))
    hours_old: float = Field(validation_alias=AliasChoices("hours_old", "hoursOld"))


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
    skip_reason: str | None = None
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
    notification_skip_reasons: list[str] = Field(default_factory=list)
    error: str | None = None
