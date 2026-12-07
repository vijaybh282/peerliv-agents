"""The application's own data: post text, review claims and effects.

Kept in a different database from the checkpoints on purpose. A member's words live only here, so
there is one place to protect and delete them. The graph state carries the post id, never the text.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


class Store:
    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS posts (post_id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS claims (thread_id TEXT PRIMARY KEY, decision TEXT NOT NULL, reviewer TEXT NOT NULL)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS effects (key TEXT PRIMARY KEY, post_id TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL)"
            )

    def close(self) -> None:
        self._db.close()

    def save_post(self, post_id: str, body: str) -> None:
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO posts VALUES (?, ?)", (post_id, body))

    def post_body(self, post_id: str) -> str:
        row = self._db.execute("SELECT body FROM posts WHERE post_id = ?", (post_id,)).fetchone()
        if row is None:
            raise KeyError(f"no post {post_id!r}")
        return row[0]

    def claim_review(self, thread_id: str, decision: str, reviewer: str) -> bool:
        """Atomically reserve a review for one answer, so two moderators cannot both resume it.

        The same reviewer sending the same decision again is allowed: that is a retry after a failure,
        not a second opinion.
        """
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO claims VALUES (?, ?, ?)", (thread_id, decision, reviewer))
        held = self._db.execute("SELECT decision, reviewer FROM claims WHERE thread_id = ?", (thread_id,)).fetchone()
        return held == (decision, reviewer)

    def record_effect(self, key: str, post_id: str, kind: str, value: str) -> bool:
        """Do something to the outside world at most once per key. False when it was already done."""
        with self._db:
            cursor = self._db.execute("INSERT OR IGNORE INTO effects VALUES (?, ?, ?, ?)", (key, post_id, kind, value))
        return cursor.rowcount == 1

    def effects(self, post_id: str) -> list[tuple[str, str]]:
        return self._db.execute("SELECT kind, value FROM effects WHERE post_id = ? ORDER BY key", (post_id,)).fetchall()

    def delete_post(self, post_id: str, thread_id: str) -> None:
        """Delete the member's text and the review claim. Effects stay as an audit trail (no text)."""
        with self._db:
            self._db.execute("DELETE FROM posts WHERE post_id = ?", (post_id,))
            self._db.execute("DELETE FROM claims WHERE thread_id = ?", (thread_id,))
