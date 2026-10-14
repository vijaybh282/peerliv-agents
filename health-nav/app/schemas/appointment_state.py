from typing import Any

from pydantic import BaseModel, Field


class AppointmentState(BaseModel):
    appointment_id: int
    trace_id: str
    step: str  # "classify_prep_item" | "suggest_questions" | "plain_language"
    raw_text: str | None = None
    prep_item_id: int | None = None
    doctor_raw_notes: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    crisis: bool = False
    blocked: bool = False
    safety_metadata: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    steps: list[str] = Field(default_factory=list)
    tool_usage: list[str] = Field(default_factory=list)


def coerce_state(state: AppointmentState | dict) -> AppointmentState:
    if isinstance(state, AppointmentState):
        return state
    return AppointmentState(**state)
