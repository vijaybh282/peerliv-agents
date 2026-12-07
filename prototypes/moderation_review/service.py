"""What an API would call: submit a post, see what is waiting, answer it, recover, forget."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from moderation_review.graph import REVIEWER_DECISIONS, Classifier, build_graph, rule_classifier, thread_id_for
from moderation_review.store import Store


class NotWaiting(Exception):
    """The post has no review waiting for an answer."""


class AlreadyClaimed(Exception):
    """Someone else has already answered this review."""


@dataclass(frozen=True)
class Review:
    post_id: str
    # "waiting" (for a person), "done", "stalled" (a step failed; recover it) or "unknown"
    status: str
    proposed: str | None = None
    final: str | None = None
    decided_by: str | None = None
    question: dict[str, Any] | None = None


class ReviewService:
    def __init__(self, store: Store, checkpointer: SqliteSaver, classifier: Classifier = rule_classifier) -> None:
        self.store = store
        self.checkpointer = checkpointer
        self.graph = build_graph(store, checkpointer, classifier)

    @staticmethod
    def _config(post_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id_for(post_id)}}

    def status(self, post_id: str) -> Review:
        snapshot = self.graph.get_state(self._config(post_id))
        values = snapshot.values
        if not values:
            return Review(post_id, "unknown")
        questions = [item.value for task in snapshot.tasks for item in task.interrupts]
        if snapshot.next and questions:
            status = "waiting"
        elif snapshot.next:
            status = "stalled"
        else:
            status = "done"
        return Review(
            post_id,
            status,
            proposed=values.get("proposed"),
            final=values.get("final"),
            decided_by=values.get("decided_by"),
            question=questions[0] if status == "waiting" else None,
        )

    def submit(self, post_id: str, body: str) -> Review:
        # Sending new input to an existing thread would start the review again, so a repeat is a read.
        current = self.status(post_id)
        if current.status != "unknown":
            return current
        self.store.save_post(post_id, body)
        self.graph.invoke({"post_id": post_id}, self._config(post_id))
        return self.status(post_id)

    def answer(self, post_id: str, decision: str, reviewer: str) -> Review:
        if decision not in REVIEWER_DECISIONS:
            raise ValueError(f"decision must be one of {REVIEWER_DECISIONS}")
        if self.status(post_id).status != "waiting":
            raise NotWaiting(post_id)
        if not self.store.claim_review(thread_id_for(post_id), decision, reviewer):
            raise AlreadyClaimed(post_id)
        self.graph.invoke(Command(resume={"decision": decision, "reviewer": reviewer}), self._config(post_id))
        return self.status(post_id)

    def recover(self, post_id: str) -> Review:
        """Run a stalled review on from its last checkpoint. Finished steps are not repeated."""
        if self.status(post_id).status == "stalled":
            self.graph.invoke(None, self._config(post_id))
        return self.status(post_id)

    def forget(self, post_id: str) -> None:
        """Delete everything held about a post: its checkpoints as well as its text."""
        self.checkpointer.delete_thread(thread_id_for(post_id))
        self.store.delete_post(post_id, thread_id_for(post_id))


@contextmanager
def open_service(data_dir: Path | str, classifier: Classifier = rule_classifier) -> Iterator[ReviewService]:
    """A service over two SQLite files. Closing and reopening it is the same as a process restart."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    store = Store(folder / "app.db")
    connection = sqlite3.connect(folder / "checkpoints.db", check_same_thread=False)
    try:
        yield ReviewService(store, SqliteSaver(connection), classifier)
    finally:
        connection.close()
        store.close()
