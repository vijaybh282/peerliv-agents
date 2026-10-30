"""A version for the approved knowledge base, so cached answers never outlive the content.

Cached trusted-education answers are keyed by a knowledge-base version. A fixed version string
(the old default was "dev") means an answer cached from an article stays valid after that article
is edited, deprecated or expires, for as long as the cache lives. This derives the version from the
content instead: it changes whenever an approved article is added, edited, deprecated, or passes
its refresh date.

Set TRUSTED_KB_VERSION to pin the version by hand (for example to force a purge).
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from threading import Lock

from app.config import settings
from app.prototypes.semantic_posts.qdrant_store import create_client

_CACHE_SECONDS = 60.0
_PAGE_SIZE = 256
_MAX_CHUNKS = 5000
_FIELDS = ["knowledgeId", "reviewStatus", "updatedAtUtc", "deprecatedAtUtc", "refreshDueAtUtc"]

_lock = Lock()
_cached: tuple[float, str] | None = None


def current_kb_version() -> str | None:
    """The version to cache answers under, or ``None`` if it cannot be worked out (do not cache)."""
    pinned = (settings.trusted_kb_version or "").strip()
    if pinned:
        return pinned

    global _cached
    now = time.monotonic()
    with _lock:
        if _cached and now - _cached[0] < _CACHE_SECONDS:
            return _cached[1]

    try:
        version = _fingerprint()
    except Exception:
        return None

    with _lock:
        _cached = (now, version)
    return version


def clear_kb_version_cache() -> None:
    global _cached
    with _lock:
        _cached = None


def _fingerprint() -> str:
    collection = settings.qdrant_trusted_knowledge_collection
    client = create_client(10.0)
    if not client.collection_exists(collection):
        return "kb-empty"

    now = datetime.now(timezone.utc)
    rows: list[str] = []
    offset = None
    while len(rows) < _MAX_CHUNKS:
        points, offset = client.scroll(
            collection_name=collection,
            limit=_PAGE_SIZE,
            offset=offset,
            with_payload=_FIELDS,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            rows.append(
                "|".join(
                    (
                        str(payload.get("knowledgeId") or ""),
                        str(payload.get("reviewStatus") or ""),
                        str(payload.get("updatedAtUtc") or ""),
                        str(payload.get("deprecatedAtUtc") or ""),
                        "expired" if _is_expired(payload.get("refreshDueAtUtc"), now) else "fresh",
                    )
                )
            )
        if offset is None:
            break

    digest = hashlib.sha256("\n".join(sorted(rows)).encode("utf-8")).hexdigest()[:16]
    return f"kb-{len(rows)}-{digest}"


def _is_expired(value: object, now: datetime) -> bool:
    if not value:
        return False
    try:
        due = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return False
    if due.tzinfo is None:
        due = due.replace(tzinfo=timezone.utc)
    return due < now
