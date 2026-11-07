from typing import Optional
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.chat import ChatRequest


class AgentState(BaseModel):
    request: ChatRequest
    trace_id: str
    intent: Optional[str] = None
    use_case: Optional[str] = None
    response_text: str = ""
    agent_name: str = ""
    effective_message: Optional[str] = None
    # Set when the member wrote in another script and the workflow runs on an English translation:
    # the text they actually sent, so safety checks can read it too.
    original_message: Optional[str] = None
    source_script: Optional[str] = None
    effective_community_id: Optional[str] = None
    follow_up: bool = False
    follow_up_action: Optional[str] = None
    blocked: bool = False
    crisis: bool = False
    steps: list[str] = Field(default_factory=list)
    tool_usage: list[str] = Field(default_factory=list)
    step_timings: dict[str, int] = Field(default_factory=dict)
    tool_timings: dict[str, int] = Field(default_factory=dict)
    tool_timing_details: list[dict[str, Any]] = Field(default_factory=list)
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    search_debug: dict[str, Any] = Field(default_factory=dict)
    rag_diagnostics: dict[str, Any] = Field(default_factory=dict)
    safety_metadata: dict[str, Any] = Field(default_factory=dict)
    resolved: bool = False
    resolution_reason: str | None = None
    no_result: bool = False
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    memory_loaded: bool = False
    memory_source: Optional[str] = None
    previous_intent: Optional[str] = None
    previous_trace_id: Optional[str] = None
    # The standalone version of a vague follow-up, when the condense step rewrote it. Intent rules,
    # search and the handlers use it in place of the message as written.
    condensed_message: Optional[str] = None
    # What the condense step did, for the trace: applied, why it was skipped, how long it took.
    condense: dict[str, Any] = Field(default_factory=dict)
    # What the prompt-injection check did, for the trace: checked, whether it flagged the message,
    # and how long it took. ``attack`` true sends the message to the generic reply.
    injection: dict[str, Any] = Field(default_factory=dict)
    follow_up_resolved_from_memory: bool = False
    search_context_refreshed: bool = False
    context_carried_forward: bool = False
