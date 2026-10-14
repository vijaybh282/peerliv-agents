"""Full rebuilds of the posts index that never leave search with an empty or half-built index.

A rebuild writes into a fresh collection named ``<base>_v<timestamp>`` and only when every batch has
been indexed does it point the ``<base>`` alias at it. If anything fails, the new collection is
deleted and the live one is untouched. Search, the incremental indexer and the sync endpoint all
use the ``<base>`` name, which Qdrant resolves through the alias.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.prototypes.semantic_posts.qdrant_store import (
    delete_collection,
    list_versioned_collections,
    resolve_alias,
    swap_alias,
)

DEFAULT_KEEP_VERSIONS = 2


def new_versioned_name(base: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d%H%M%S")
    return f"{base}_v{stamp}"


def finish_rebuild(base: str, built: str, *, keep: int = DEFAULT_KEEP_VERSIONS) -> dict[str, Any]:
    """Make ``built`` the live index and prune old versions, always keeping the live one."""
    swapped = swap_alias(base, built)
    clear_semantic_search_caches()

    live = resolve_alias(base)
    old = [name for name in list_versioned_collections(base) if name != live]
    # `keep` counts the live collection, so keep - 1 of the older ones stay as a rollback.
    stale = old[: max(len(old) - max(keep - 1, 0), 0)]
    for name in stale:
        delete_collection(name)

    return {
        "live": live,
        "previous": swapped["previous"],
        "replacedPlainCollection": swapped["replacedPlainCollection"],
        "pruned": stale,
    }


def abandon_rebuild(built: str) -> None:
    """Throw away a half-built collection after a failed rebuild."""
    try:
        delete_collection(built)
    except Exception:  # cleanup must not hide the original failure
        pass
