from langgraph.graph import END, StateGraph

from app.nodes.assess_context import assess_context
from app.nodes.classify import classify_content
from app.nodes.format_output import format_output
from app.nodes.make_decision import make_decision
from app.schemas.state import ModerationState, coerce_state


def route_after_classify(state: ModerationState) -> str:
    state = coerce_state(state)
    c = state.classification
    if not c:
        return "make_decision"
    if c.is_safe >= 0.90 and c.is_community_content >= 0.80:
        return "make_decision"
    return "assess_context"


def build_graph():
    graph = StateGraph(ModerationState)
    graph.add_node("classify", classify_content)
    graph.add_node("assess_context", assess_context)
    graph.add_node("make_decision", make_decision)
    graph.add_node("format_output", format_output)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "make_decision": "make_decision",
            "assess_context": "assess_context",
        },
    )
    graph.add_edge("assess_context", "make_decision")
    graph.add_edge("make_decision", "format_output")
    graph.add_edge("format_output", END)
    return graph.compile()


moderation_graph = build_graph()
