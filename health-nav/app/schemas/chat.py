from datetime import datetime
from typing import Optional
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class SearchResultContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    post_id: Optional[str] = Field(default=None, alias="postId")
    title: str
    excerpt: str
    community_name: Optional[str] = Field(default=None, alias="communityName")


class SearchConversationContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    last_query: Optional[str] = Field(default=None, alias="lastQuery")
    community_id: Optional[str] = Field(default=None, alias="communityId")
    community_name: Optional[str] = Field(default=None, alias="communityName")
    result_count: int = Field(default=0, alias="resultCount")
    results: list[SearchResultContext] = Field(default_factory=list)
    # Every post already shown for this search across "show more" turns. `results` keeps only the
    # latest few for summaries, so this is what stops an older post coming back.
    shown_post_ids: list[str] = Field(default_factory=list, alias="shownPostIds")

    @field_validator("shown_post_ids", mode="before")
    @classmethod
    def normalize_legacy_null_shown_post_ids(cls, value):
        return [] if value is None else value


class RewriteConversationContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    title: Optional[str] = None
    body: Optional[str] = None


class CommunityConversationContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    recommended_community: Optional[str] = Field(default=None, alias="recommendedCommunity")
    reasoning: Optional[str] = None
    suggested_tags: list[str] = Field(default_factory=list, alias="suggestedTags")


class StructuredConversationContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    search: Optional[SearchConversationContext] = None
    rewrite: Optional[RewriteConversationContext] = None
    community: Optional[CommunityConversationContext] = None


class ConversationTurnContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    context_version: int = Field(default=1, alias="contextVersion")
    trace_id: Optional[str] = Field(default=None, alias="traceId")
    conversation_id: Optional[str] = Field(default=None, alias="conversationId")
    user_message: Optional[str] = Field(default=None, alias="userMessage")
    assistant_response: Optional[str] = Field(default=None, alias="assistantResponse")
    intent: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("intent", "previousIntent"),
    )
    previous_intent: Optional[str] = Field(default=None, alias="previousIntent")
    agent_name: Optional[str] = Field(default=None, alias="agentName")
    steps: list[str] = Field(default_factory=list)
    tool_usage: list[str] = Field(default_factory=list, alias="toolUsage")
    started_at_utc: Optional[datetime] = Field(default=None, alias="startedAtUtc")
    origin: Optional[str] = None
    structured_context: Optional[StructuredConversationContext] = Field(
        default=None,
        alias="structuredContext",
    )


class HistoryTurn(BaseModel):
    """One earlier exchange in this conversation, read from the API's transcript store."""

    model_config = ConfigDict(populate_by_name=True)

    user_message: Optional[str] = Field(default=None, alias="userMessage")
    assistant_response: Optional[str] = Field(default=None, alias="assistantResponse")
    intent: Optional[str] = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    user_id: str = Field(alias="userId")
    message: str = Field(min_length=1, max_length=4000)
    mode: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("mode", "chatMode", "agentMode", "selectedMode"),
    )
    community_id: Optional[str] = Field(default=None, alias="communityId")
    conversation_id: Optional[str] = Field(default=None, alias="conversationId")
    recent_context: Optional[ConversationTurnContext] = Field(
        default=None,
        alias="recentContext",
    )
    # The last few exchanges, oldest first, loaded by the API from its transcript store. Used only
    # to turn a vague follow-up into a standalone question (see app/services/condense.py). Absent
    # or empty when the conversation is new or the API has the feature off.
    history: list[HistoryTurn] = Field(default_factory=list)

    @field_validator("history", mode="before")
    @classmethod
    def normalize_null_history(cls, value):
        return [] if value is None else value
