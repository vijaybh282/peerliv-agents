"""Keep the posts index in step with the PeerLiv API.

The API does not tell this service when a post is published, edited, removed or deleted, so without
a sync a new post is not searchable until someone rebuilds the index by hand. One pass here:

1. walks every post the API currently shows to members (paged by id),
2. embeds the ones whose text changed (unchanged posts are skipped by content hash, so repeated
   passes cost almost nothing), and
3. removes index entries for posts the API no longer shows.

Every step is idempotent (stable point ids, content hashes), so overlapping passes from several
replicas waste a little work but cannot corrupt the index.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
from app.prototypes.semantic_posts.qdrant_store import delete_posts, iter_indexed_post_ids
from app.prototypes.semantic_posts.service import index_posts

logger = logging.getLogger(__name__)

PAGE_SIZE = 200
# If a pass wants to remove more than this share of the index, the API probably answered wrongly
# (wrong environment, empty database), so nothing is removed.
MAX_REMOVE_FRACTION = 0.5


def _numeric(post_id: str) -> int:
    try:
        return int(post_id)
    except (TypeError, ValueError):
        return 0


async def sync_posts(*, trace_id: str | None = None, collection_name: str | None = None) -> dict[str, Any]:
    """Run one sync pass. Raises if the API cannot be read, leaving the index as it was."""
    started = time.perf_counter()
    visible: set[str] = set()
    indexed = unchanged = 0
    after_post_id = 0

    while True:
        posts = await fetch_indexable_posts(limit=PAGE_SIZE, after_post_id=after_post_id, trace_id=trace_id)
        if not posts:
            break
        visible.update(post.post_id for post in posts)
        result = await asyncio.to_thread(
            index_posts, posts, recreate_collection=False, collection_name=collection_name
        )
        indexed += int(result.get("indexed", 0))
        unchanged += int(result.get("unchanged", 0))

        last_id = max(_numeric(post.post_id) for post in posts)
        if len(posts) < PAGE_SIZE or last_id <= after_post_id:
            break
        after_post_id = last_id

    removed, removal_skipped = await asyncio.to_thread(_remove_orphans, visible, collection_name)

    summary = {
        "visiblePosts": len(visible),
        "indexed": indexed,
        "unchanged": unchanged,
        "removed": removed,
        "removalSkipped": removal_skipped,
        "durationMs": round((time.perf_counter() - started) * 1000),
    }
    logger.info("post_sync_completed %s", summary)
    return summary


def _remove_orphans(visible: set[str], collection_name: str | None) -> tuple[int, str | None]:
    """Delete index entries for posts that were not in the visible set. Returns (removed, reason)."""
    indexed_ids = list(dict.fromkeys(iter_indexed_post_ids(collection_name=collection_name)))
    orphans = [post_id for post_id in indexed_ids if post_id not in visible]
    if not orphans:
        return 0, None
    if not visible:
        return 0, "api_returned_no_posts"
    if len(orphans) / len(indexed_ids) > MAX_REMOVE_FRACTION:
        logger.warning(
            "post_sync_removal_refused orphans=%d indexed=%d (more than %.0f%% of the index)",
            len(orphans), len(indexed_ids), MAX_REMOVE_FRACTION * 100,
        )
        return 0, "too_many_to_remove"
    return delete_posts(orphans, collection_name=collection_name), None


async def run_sync_loop(*, interval_seconds: int, on_startup: bool, startup_delay_seconds: float = 20.0) -> None:
    """Sync once shortly after start (a container that was asleep catches up), then on a timer."""
    interval = max(int(interval_seconds), 60)
    if on_startup:
        await asyncio.sleep(startup_delay_seconds)
        await _safe_pass()
    while True:
        await asyncio.sleep(interval)
        await _safe_pass()


async def _safe_pass() -> None:
    try:
        await sync_posts()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # the loop must survive an API or Qdrant hiccup and try again
        logger.warning("post_sync_failed error_type=%s error=%s", type(exc).__name__, str(exc)[:200])
