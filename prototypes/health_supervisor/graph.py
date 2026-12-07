"""The supervisor graph.

    safety_gate -> supervisor <-> peer_experiences / education (in parallel when both are chosen)
                      |
                      v
                   compose

What the model may not decide is fixed in code:

* The safety gate runs first, so a crisis message never reaches the supervisor.
* Only known workers run, each at most once, within a limited number of rounds.
* The answer is assembled in code, so posts and reviewed articles stay in separate sections.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from health_supervisor.planners import Planner, rule_planner
from health_supervisor.workers import EDUCATION, PEER, Tool, build_worker, default_tools

MAX_ROUNDS = 3
CRISIS_PHRASES = ("end my life", "kill myself", "no reason to live")
CRISIS_REPLY = (
    "It sounds like you are going through something very painful. Please contact local emergency services "
    "or a crisis line now, or tell someone near you."
)
NOTHING_REPLY = "I could not find anything for that in community posts or reviewed articles."
SECTIONS = (
    (PEER, "What members shared (experiences, not medical advice)"),
    (EDUCATION, "Reviewed information"),
)


class SupervisorState(TypedDict, total=False):
    question: str
    results: Annotated[list[dict[str, Any]], operator.add]  # parallel workers append to it
    next_workers: list[str]
    rounds: int
    trace: Annotated[list[str], operator.add]
    answer: str


class Task(TypedDict):
    question: str


def build_graph(planner: Planner = rule_planner, tools: dict[str, Tool] | None = None):
    tools = tools or default_tools()
    workers = {name: build_worker(tool) for name, tool in tools.items()}

    def safety_gate(state: SupervisorState) -> SupervisorState:
        if any(phrase in state["question"].lower() for phrase in CRISIS_PHRASES):
            return {"answer": CRISIS_REPLY, "trace": ["safety_gate: crisis"]}
        return {"trace": ["safety_gate: ok"]}

    def supervisor(state: SupervisorState) -> SupervisorState:
        rounds = state.get("rounds", 0) + 1
        results = state.get("results", [])
        if rounds > MAX_ROUNDS:
            return {"next_workers": [], "rounds": rounds, "trace": ["supervisor: round limit"]}
        done = {result["worker"] for result in results}
        proposed = planner(state["question"], results)
        chosen = [name for name in dict.fromkeys(proposed) if name in workers and name not in done]
        return {"next_workers": chosen, "rounds": rounds, "trace": [f"supervisor: {', '.join(chosen) or 'finish'}"]}

    def worker_node(name: str):
        def run(task: Task) -> SupervisorState:
            try:
                found = workers[name].invoke({"question": task["question"]})["found"]
                status = "ok"
            except Exception:  # one worker failing must not lose the other's work
                found, status = [], "failed"
            return {"results": [{"worker": name, "found": found, "status": status}], "trace": [f"{name}: {status}"]}

        return run

    def compose(state: SupervisorState) -> SupervisorState:
        results = {result["worker"]: result for result in state.get("results", [])}
        parts = []
        for name, title in SECTIONS:
            result = results.get(name)
            if result is None:
                continue
            if result["status"] == "failed":
                parts.append(f"{title}\nThis search is unavailable right now.")
            elif result["found"]:
                parts.append(title + "\n" + "\n".join(f"- {item}" for item in result["found"]))
        return {"answer": "\n\n".join(parts) or NOTHING_REPLY}

    def after_safety(state: SupervisorState) -> str:
        return END if state.get("answer") else "supervisor"

    def dispatch(state: SupervisorState):
        # One Send per chosen worker: they run in the same step, then the supervisor runs once.
        return [Send(name, {"question": state["question"]}) for name in state["next_workers"]] or "compose"

    graph = StateGraph(SupervisorState)
    graph.add_node("safety_gate", safety_gate)
    graph.add_node("supervisor", supervisor)
    graph.add_node("compose", compose)
    for name in workers:
        graph.add_node(name, worker_node(name))
        graph.add_edge(name, "supervisor")
    graph.add_edge(START, "safety_gate")
    graph.add_conditional_edges("safety_gate", after_safety, ["supervisor", END])
    graph.add_conditional_edges("supervisor", dispatch, [*workers, "compose"])
    graph.add_edge("compose", END)
    return graph.compile()


def ask(graph, question: str) -> SupervisorState:
    return graph.invoke({"question": question})
