import uuid

from langgraph.graph import StateGraph, END

from app.nodes.appointment_safety import safety_check_appointment
from app.nodes.classify_prep_item import classify_prep_item
from app.nodes.output_safety_appointment import output_safety_check_appointment
from app.nodes.plain_language import plain_language
from app.nodes.suggest_questions import suggest_questions
from app.schemas.appointment_state import AppointmentState
from app.services.langsmith_tracing import configure_langsmith_environment, langsmith_run_context

configure_langsmith_environment()


def route_after_safety(state: AppointmentState) -> str:
    if state.blocked or state.crisis or state.safety_metadata.get("redFlagCategory"):
        return "crisis"
    return state.step


def build_appointment_graph():
    graph = StateGraph(AppointmentState)

    graph.add_node("safety_check_appointment", safety_check_appointment)
    graph.add_node("classify_prep_item", classify_prep_item)
    graph.add_node("suggest_questions", suggest_questions)
    graph.add_node("plain_language", plain_language)
    graph.add_node("output_safety_check_appointment", output_safety_check_appointment)

    graph.set_entry_point("safety_check_appointment")

    graph.add_conditional_edges(
        "safety_check_appointment",
        route_after_safety,
        {
            "classify_prep_item": "classify_prep_item",
            "suggest_questions": "suggest_questions",
            "plain_language": "plain_language",
            "crisis": "output_safety_check_appointment",
        },
    )

    graph.add_edge("classify_prep_item", "output_safety_check_appointment")
    graph.add_edge("suggest_questions", "output_safety_check_appointment")
    graph.add_edge("plain_language", "output_safety_check_appointment")
    graph.add_edge("output_safety_check_appointment", END)

    return graph.compile()


compiled_appointment_graph = build_appointment_graph()


async def run_appointment_workflow(
    *,
    appointment_id: int,
    step: str,
    trace_id: str | None = None,
    raw_text: str | None = None,
    prep_item_id: int | None = None,
    doctor_raw_notes: str | None = None,
) -> AppointmentState:
    initial_state = AppointmentState(
        appointment_id=appointment_id,
        trace_id=trace_id or uuid.uuid4().hex[:12],
        step=step,
        raw_text=raw_text,
        prep_item_id=prep_item_id,
        doctor_raw_notes=doctor_raw_notes,
    )

    with langsmith_run_context("runtime"):
        result = await compiled_appointment_graph.ainvoke(initial_state)

    if isinstance(result, AppointmentState):
        return result
    return AppointmentState(**result)
