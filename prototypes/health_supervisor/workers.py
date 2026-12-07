"""The two workers. Each is its own small graph with its own state and its own tool.

A worker sees only the question, never the supervisor's state or the other worker's results. The tools
search a few made-up posts and articles, so the prototype needs no database or index.
"""

from __future__ import annotations

import re
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

PEER = "peer_experiences"
EDUCATION = "education"

POSTS = (
    ("PCOS fatigue that nobody believes", "I was tired all day with PCOS. Short walks and regular meals helped me."),
    ("Budget acne routine", "Cleanser, niacinamide and sunscreen worked for my acne."),
    ("Night shifts wrecked my sleep", "Blackout curtains and a fixed wake time helped my sleep."),
    ("Telling my family about anxiety", "I wrote it down first, which made the anxiety talk easier."),
)
ARTICLES = (
    ("What PCOS is", "PCOS is a hormone condition that can affect periods, skin and energy."),
    ("What HbA1c measures", "HbA1c shows average blood sugar over about three months. It relates to diabetes."),
    ("Thyroid function tests", "TSH and T4 tests show how the thyroid is working."),
)
_STOPWORDS = frozenset(
    "a about and are be can do does find for from get has have how i is it me my of on or others posts "
    "should that the their there they to what with".split()
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOPWORDS


def search(corpus: tuple[tuple[str, str], ...], question: str, limit: int = 2) -> list[str]:
    wanted = _words(question)
    scored = [(len(wanted & _words(f"{title} {body}")), title, body) for title, body in corpus]
    matches = sorted((item for item in scored if item[0]), key=lambda item: -item[0])
    return [f"{title}: {body}" for _, title, body in matches[:limit]]


Tool = Callable[[str], list[str]]


class WorkerState(TypedDict, total=False):
    question: str
    found: list[str]


def build_worker(tool: Tool):
    def retrieve(state: WorkerState) -> WorkerState:
        return {"found": tool(state["question"])}

    graph = StateGraph(WorkerState)
    graph.add_node("retrieve", retrieve)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", END)
    return graph.compile()


def default_tools() -> dict[str, Tool]:
    return {
        PEER: lambda question: search(POSTS, question),
        EDUCATION: lambda question: search(ARTICLES, question),
    }
