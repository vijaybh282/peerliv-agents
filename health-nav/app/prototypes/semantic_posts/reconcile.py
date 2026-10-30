"""Find and remove index entries for posts that are no longer visible.

Posts are indexed by upsert only, and nothing in the PeerLiv API tells this service when a post is
deleted, removed by a moderator or unpublished. Those posts stay in Qdrant and keep being quoted.
Search already hides them at read time (SEMANTIC_VALIDATE_POSTS); this job removes them for good.
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.internal_api import fetch_visible_post_ids
from app.prototypes.semantic_posts.qdrant_store import delete_posts, iter_indexed_post_ids

# A rebuild that wipes most of the index almost certainly means the API answered wrongly (empty
# database, wrong environment), not that most posts were deleted.
DEFAULT_MAX_DELETE_FRACTION = 0.5
_SAMPLE_SIZE = 20


class ReconcileError(RuntimeError):
    pass


def reconcile_posts(
    *,
    delete: bool = False,
    collection_name: str | None = None,
    max_delete_fraction: float = DEFAULT_MAX_DELETE_FRACTION,
) -> dict[str, Any]:
    """Compare the index with what the API says is visible.

    With ``delete=False`` (the default) nothing is changed and the result says what would be
    removed. Raises ``ReconcileError`` if the API cannot be asked.
    """
    collection = collection_name or settings.qdrant_posts_collection
    indexed = list(dict.fromkeys(iter_indexed_post_ids(collection_name=collection)))

    visible = fetch_visible_post_ids(indexed, timeout=30.0)
    if visible is None:
        raise ReconcileError("Could not ask the PeerLiv API which posts are visible; nothing was changed.")

    orphans = [post_id for post_id in indexed if post_id not in visible]
    result: dict[str, Any] = {
        "collection": collection,
        "indexed": len(indexed),
        "orphaned": len(orphans),
        "orphanSample": orphans[:_SAMPLE_SIZE],
        "deleted": 0,
        "dryRun": not delete,
    }
    if not delete or not orphans:
        return result

    if indexed and len(orphans) / len(indexed) > max_delete_fraction:
        raise ReconcileError(
            f"Refusing to delete {len(orphans)} of {len(indexed)} indexed posts "
            f"(more than {max_delete_fraction:.0%}). Check that the API points at the right "
            "environment, then raise max_delete_fraction if this is really intended."
        )

    result["deleted"] = delete_posts(orphans, collection_name=collection)
    return result
