import uuid
from langgraph.graph import StateGraph, END

from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.nodes.safety import safety_check
from app.nodes.classify import classify_intent
from app.nodes.condense import condense_question
from app.nodes.handlers import handle_intent
from app.nodes.output_safety import output_safety_check
from app.nodes.prompt_shield import prompt_shield
from app.services.query_language import prepare_message
from app.services.langsmith_tracing import (
    TraceKind,
    build_langsmith_config,
    configure_langsmith_environment,
    langsmith_run_context,
)
from app.services.token_usage import (
    TokenUsageCallback,
    reset_current_token_collector,
    set_current_token_collector,
)


configure_langsmith_environment()


def route_after_safety(state: AgentState) -> str:
    if state.blocked:
        return "end"
    return "shield"


def route_after_classify(state: AgentState) -> str:
    return "handle"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("safety_check", safety_check)
    graph.add_node("prompt_shield", prompt_shield)
    graph.add_node("condense_question", condense_question)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("handle_intent", handle_intent)
    graph.add_node("output_safety_check", output_safety_check)

    graph.set_entry_point("safety_check")

    graph.add_conditional_edges(
        "safety_check",
        route_after_safety,
        {
            "shield": "prompt_shield",
            "end": END,
        },
    )

    graph.add_edge("prompt_shield", "condense_question")
    graph.add_edge("condense_question", "classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "handle": "handle_intent",
        },
    )

    graph.add_edge("handle_intent", "output_safety_check")
    graph.add_edge("output_safety_check", END)

    return graph.compile()


compiled_graph = build_graph()


async def run_workflow(
    request: ChatRequest,
    trace_id: str | None = None,
    *,
    langsmith_trace_kind: TraceKind = "runtime",
    langsmith_tags: list[str] | None = None,
    langsmith_metadata: dict | None = None,
) -> AgentState:
    token_collector = TokenUsageCallback()
    token_context = set_current_token_collector(token_collector)
    try:
        # A message in another script is translated once here, so the safety check, intent rules,
        # search and templates all run on English. Counted in the same token usage as the rest.
        language = await prepare_message(request.message)
        if language.translated:
            request = request.model_copy(update={"message": language.text})
        initial_state = AgentState(
            request=request,
            trace_id=trace_id or uuid.uuid4().hex[:12],
            effective_message=request.message,
            original_message=language.original,
            source_script=language.script,
            effective_community_id=request.community_id,
            memory_loaded=request.recent_context is not None,
            memory_source=_memory_source(request),
            previous_intent=(
                request.recent_context.previous_intent or request.recent_context.intent
                if request.recent_context
                else None
            ),
            previous_trace_id=request.recent_context.trace_id if request.recent_context else None,
        )
        with langsmith_run_context(langsmith_trace_kind):
            result = await compiled_graph.ainvoke(
                initial_state,
                config=build_langsmith_config(
                    request,
                    initial_state.trace_id,
                    trace_kind=langsmith_trace_kind,
                    extra_tags=langsmith_tags,
                    extra_metadata=langsmith_metadata,
                ),
            )
    finally:
        reset_current_token_collector(token_context)

    if isinstance(result, AgentState):
        state = result
    else:
        state = AgentState(**result)

    state.prompt_tokens = token_collector.usage.prompt_tokens
    state.completion_tokens = token_collector.usage.completion_tokens
    state.total_tokens = token_collector.usage.total_tokens
    state.llm_calls = state.llm_calls + token_collector.llm_calls
    state.cost_usd = _sum_cost(state.llm_calls)
    state.no_result = bool(state.search_debug.get("noResult"))
    state.resolved, state.resolution_reason = _resolution_status(state)
    return state


def _memory_source(request: ChatRequest) -> str:
    if not request.recent_context:
        return "none"
    return request.recent_context.origin or "client"


def _sum_cost(llm_calls: list[dict]) -> float:
    return sum(
        float(call.get("totalCostUsd") or 0)
        for call in llm_calls
        if isinstance(call.get("totalCostUsd"), (int, float))
    )


def _resolution_status(state: AgentState) -> tuple[bool, str]:
    if state.blocked:
        return False, "blocked"
    if state.crisis or state.intent == "crisis_or_safety":
        return False, "blocked"
    if state.no_result:
        return False, "no_result"
    if state.agent_name == "FallbackHandler" or state.intent in {None, "unknown"}:
        return False, "fallback"
    if state.tool_usage or state.search_debug.get("resultCount", 0) > 0:
        return True, "grounded_context"
    return False, "fallback"
