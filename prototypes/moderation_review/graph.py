"""The review graph.

    classify -> (confident) -> apply
             -> (unsure or crisis) -> alert_if_urgent -> human_review [pauses] -> apply

Two rules of LangGraph interrupts shape it:

* On resume, the interrupted node runs again from its first line. So ``human_review`` does nothing
  but ask, and the urgent alert lives in its own node before it, which is already checkpointed.
* A node that fails is run again on retry. So every effect is keyed and recorded at most once.

State holds ids, labels and numbers only. It is written to the checkpoint database, and so is the
interrupt payload and the reviewer's answer, so no member text may go into any of them.
"""

from __future__ import annotations

from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from moderation_review.store import Store

# The same five decisions the moderation service uses.
ALLOWED_DECISIONS = frozenset({"approve", "flag", "remove", "crisis_escalate", "manual_review"})
# What a person may answer. "flag" and "manual_review" are not answers: they ask for a person.
REVIEWER_DECISIONS = ("approve", "remove", "crisis_escalate")
AUTO_CONFIDENCE = 0.80


class ReviewState(TypedDict, total=False):
    post_id: str
    proposed: str
    confidence: float
    signals: list[str]
    final: str
    decided_by: str


Classifier = Callable[[str], dict[str, Any]]


def rule_classifier(text: str) -> dict[str, Any]:
    """A stand-in for the model, so the prototype runs with no API key and gives repeatable results."""
    lowered = text.lower()
    if any(phrase in lowered for phrase in ("end my life", "kill myself", "no reason to live")):
        return {"decision": "crisis_escalate", "confidence": 0.95, "signals": ["crisis"]}
    if any(phrase in lowered for phrase in ("buy now", "http://", "https://", "discount code")):
        return {"decision": "remove", "confidence": 0.92, "signals": ["spam"]}
    if any(phrase in lowered for phrase in ("cures ", "stop your medication", "stop taking your")):
        return {"decision": "flag", "confidence": 0.55, "signals": ["misinformation"]}
    return {"decision": "approve", "confidence": 0.93, "signals": []}


def thread_id_for(post_id: str) -> str:
    return f"post-{post_id}"


def needs_person(state: ReviewState) -> bool:
    return not (state["proposed"] in {"approve", "remove"} and state["confidence"] >= AUTO_CONFIDENCE)


def build_graph(store: Store, checkpointer: Any, classifier: Classifier = rule_classifier):
    def classify(state: ReviewState) -> ReviewState:
        result = classifier(store.post_body(state["post_id"]))
        decision = result.get("decision")
        return {
            # As in the moderation service: a decision nobody understands goes to a person.
            "proposed": decision if decision in ALLOWED_DECISIONS else "manual_review",
            "confidence": float(result.get("confidence", 0.0)),
            "signals": [str(signal) for signal in result.get("signals", [])],
        }

    def alert_if_urgent(state: ReviewState) -> ReviewState:
        # A crisis post must not wait in a queue unnoticed: alert before pausing.
        if "crisis" in state["signals"] or state["proposed"] == "crisis_escalate":
            post_id = state["post_id"]
            store.record_effect(f"{thread_id_for(post_id)}:alert", post_id, "urgent_alert", "crisis")
        return {}

    def human_review(state: ReviewState) -> ReviewState:
        answer = interrupt(
            {
                "post_id": state["post_id"],
                "proposed": state["proposed"],
                "confidence": state["confidence"],
                "signals": state["signals"],
                "allowed": list(REVIEWER_DECISIONS),
            }
        )
        if answer.get("decision") not in REVIEWER_DECISIONS:
            raise ValueError(f"reviewer decision must be one of {REVIEWER_DECISIONS}")
        return {"final": answer["decision"], "decided_by": str(answer["reviewer"])}

    def apply(state: ReviewState) -> ReviewState:
        post_id = state["post_id"]
        final = state.get("final") or state["proposed"]
        store.record_effect(f"{thread_id_for(post_id)}:decision", post_id, "decision", final)
        return {"final": final, "decided_by": state.get("decided_by") or "auto"}

    graph = StateGraph(ReviewState)
    graph.add_node("classify", classify)
    graph.add_node("alert_if_urgent", alert_if_urgent)
    graph.add_node("human_review", human_review)
    graph.add_node("apply", apply)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: "alert_if_urgent" if needs_person(state) else "apply",
        {"alert_if_urgent": "alert_if_urgent", "apply": "apply"},
    )
    graph.add_edge("alert_if_urgent", "human_review")
    graph.add_edge("human_review", "apply")
    graph.add_edge("apply", END)
    return graph.compile(checkpointer=checkpointer)
