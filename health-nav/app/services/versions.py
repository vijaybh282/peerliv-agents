"""What produced an answer: the build, models, index, knowledge base, rules and switches in force.

Added to every trace as ``traceMetadata.versions`` so any answer can be reconstructed later ("which
index and which safety rules were live when this was said?"). The chat model deployment used by each
model call is already recorded per call in ``llmCalls``; this covers the rest.

Most of it is fixed for the life of the process and computed once. Two parts change while the service
runs (which index version the posts alias points at, and the approved knowledge-base version). They
come from Qdrant, so they are refreshed in the background and read from a cache, never fetched on
the request path.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_REFRESH_SECONDS = 300.0
_dynamic: dict[str, Any] = {"postsIndex": None, "knowledgeBase": None, "refreshedAt": 0.0}
_static_cache: dict[str, Any] | None = None


def _fingerprint(*parts: object) -> str:
    digest = hashlib.sha256("\n".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return digest[:12]


def _static() -> dict[str, Any]:
    """Facts that cannot change without a restart."""
    global _static_cache
    if _static_cache is not None:
        return _static_cache

    from app.services import red_flags

    safety_rules = _fingerprint(
        sorted(red_flags.CRISIS_TERMS),
        sorted(red_flags.CRISIS_TERMS_ROMANIZED),
        sorted(red_flags.CRISIS_STEMS_NATIVE),
        sorted((category, sorted(terms)) for category, terms in red_flags.RED_FLAG_TERMS.items()),
    )

    classify_prompt = None
    try:
        from app.nodes.classify import CLASSIFY_PROMPT

        classify_prompt = _fingerprint(CLASSIFY_PROMPT)
    except Exception:  # a missing prompt must never break tracing
        logger.debug("classify prompt fingerprint unavailable", exc_info=True)

    _static_cache = {
        "service": {
            "name": "health-nav",
            "gitSha": settings.git_sha,
            "environment": settings.app_env,
            "containerRevision": os.getenv("CONTAINER_APP_REVISION") or None,
        },
        "models": {
            "chatDeployment": settings.azure_openai_deployment or None,
            "embeddingDeployment": settings.azure_openai_embedding_deployment or None,
            "embeddingModel": settings.azure_openai_embedding_model,
            "embeddingDimensions": settings.azure_openai_embedding_dimensions or None,
        },
        "rules": {
            "safetyRules": safety_rules,
            "classifyPrompt": classify_prompt,
        },
        "settings": {
            "postsCollection": settings.qdrant_posts_collection,
            "trustedCollection": settings.qdrant_trusted_knowledge_collection,
            "topicRerankWeight": settings.semantic_topic_rerank_weight,
            "semanticMinScore": settings.semantic_min_score,
            "trustedMinScore": settings.rag_trusted_min_score,
            "hybridSearch": settings.use_hybrid_search,
            "llmRerank": settings.semantic_llm_rerank_enabled,
            "dedupeResults": settings.semantic_dedupe_results,
            "validatePosts": settings.semantic_validate_posts,
            "translateQueries": settings.query_translation_enabled,
            "indexReplies": settings.index_post_replies,
        },
    }
    return _static_cache


def build_versions(result: Any = None) -> dict[str, Any]:
    """The versions block for one trace. Cheap: no network calls."""
    versions = {**_static()}
    versions["index"] = {
        "postsIndex": _dynamic["postsIndex"],
        "knowledgeBase": _dynamic["knowledgeBase"],
        "refreshedAtEpoch": round(_dynamic["refreshedAt"]) or None,
    }
    if result is not None and getattr(result, "source_script", None):
        versions["language"] = {
            "sourceScript": result.source_script,
            "translatedToEnglish": bool(getattr(result, "original_message", None)),
        }
    return versions


def _lookup_dynamic() -> dict[str, Any]:
    """Blocking Qdrant lookups; run off the event loop."""
    from app.prototypes.semantic_posts.qdrant_store import resolve_alias
    from app.prototypes.trusted_knowledge.kb_version import current_kb_version

    posts_index = None
    try:
        posts_index = resolve_alias(settings.qdrant_posts_collection) or settings.qdrant_posts_collection
    except Exception:
        logger.debug("posts index version lookup failed", exc_info=True)

    knowledge_base = None
    try:
        knowledge_base = current_kb_version()
    except Exception:
        logger.debug("knowledge base version lookup failed", exc_info=True)

    return {"postsIndex": posts_index, "knowledgeBase": knowledge_base}


async def refresh_dynamic(*, force: bool = False) -> None:
    """Refresh the index and knowledge-base versions if they are stale. Never raises."""
    if not settings.trace_version_lookup_enabled:
        return
    if not force and time.time() - _dynamic["refreshedAt"] < _REFRESH_SECONDS:
        return
    try:
        found = await asyncio.to_thread(_lookup_dynamic)
    except Exception:
        logger.debug("version refresh failed", exc_info=True)
        return
    _dynamic.update(found)
    _dynamic["refreshedAt"] = time.time()


def reset_for_tests() -> None:
    global _static_cache
    _static_cache = None
    _dynamic.update({"postsIndex": None, "knowledgeBase": None, "refreshedAt": 0.0})
