from pydantic import BaseModel, Field


class CommunityNorm(BaseModel):
    name: str
    description: str


class Community(BaseModel):
    community_id: str
    slug: str
    name: str
    norms: list[CommunityNorm] = Field(default_factory=list)
