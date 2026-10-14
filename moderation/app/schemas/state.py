from pydantic import BaseModel, Field


class AuthorContext(BaseModel):
    post_count:           int   = 0
    warning_count:        int   = 0
    account_age_days:     int   = 0
    is_verified:          bool  = False
    prior_violations:     int   = 0
    distress_post_count:  int   = 0     # crisis-flagged posts last 30 days
    recent_post_titles:   list[str] = Field(default_factory=list)


class ClassificationResult(BaseModel):
    is_safe:              float = 0.0
    is_misinformation:    float = 0.0
    is_crisis_signal:     float = 0.0
    is_spam:              float = 0.0
    is_promotional:       float = 0.0
    is_harassment:        float = 0.0
    is_sexual:            float = 0.0
    is_violence:          float = 0.0
    is_medical_advice:    float = 0.0
    is_community_content: float = 0.0
    content_safety_checked: bool = False


class ModerationState(BaseModel):
    # Inputs
    title:          str | None
    body:           str
    community_name: str
    content_type:   str
    content_id:     int | None  = None
    author_user_id: int | None  = None
    trace_id:       str | None  = None

    # Populated during workflow
    classification:    ClassificationResult | None  = None
    author_context:    AuthorContext | None          = None
    community_norms:   str | None                   = None
    decision:          str | None                   = None    # approve/flag/remove/crisis_escalate/manual_review
    confidence:        float                        = 0.0
    reason:            str                          = ""
    author_message:    str | None                   = None
    escalation_note:   str | None                   = None
    dimensions_flagged: list[str]                   = Field(default_factory=list)
    routing:           dict                         = Field(default_factory=dict)
    error:             str | None                   = None


def coerce_state(value: "ModerationState | dict") -> ModerationState:
    if isinstance(value, ModerationState):
        return value

    validator = getattr(ModerationState, "model_validate", None)
    if callable(validator):
        return validator(value)

    return ModerationState.parse_obj(value)
