from pydantic import BaseModel, Field


class AuthorContext(BaseModel):
    author_id: str
    reputation_score: float = 0.0
    prior_flags: int = 0
    notes: list[str] = Field(default_factory=list)
