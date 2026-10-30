from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import settings
from app.prototypes.semantic_posts.cache import QUERY_EMBEDDING_CACHE, sha256_hex
from app.prototypes.semantic_posts.embeddings import embed_query
from app.prototypes.semantic_posts.qdrant_store import (
    _extract_vector_size,
    _qdrant_imports,
    create_client,
)
from app.prototypes.semantic_posts.text import normalize_text
from app.prototypes.trusted_knowledge.kb_version import current_kb_version
from app.schemas.state import AgentState

SEMANTIC_RESPONSE_CACHE_VERSION = "v1"
SEMANTIC_RESPONSE_CACHE_SCOPE = "trusted_education"
SEMANTIC_RESPONSE_CACHE_LANGUAGE = "en"
CACHEABLE_INTENTS = {"health_education"}
QUERY_EMBEDDING_TTL_SECONDS = 24 * 60 * 60

PAYLOAD_FIELDS = [
    "queryText",
    "response",
    "scope",
    "condition",
    "communityId",
    "language",
    "kbVersion",
    "createdAt",
    "expiresAt",
    "hitCount",
    "cacheVersion",
]

_CONDITION_ALIASES = {
    "pcos": ("pcos", "polycystic"),
    "diabetes": ("diabetes", "hba1c", "a1c", "blood sugar", "insulin"),
    "thyroid": ("thyroid", "tsh", "t3", "t4", "levothyroxine"),
    "mental_health": ("anxiety", "panic attack", "depression", "ssri"),
    "acne": ("acne", "isotretinoin"),
}


@dataclass(frozen=True)
class SemanticCacheScope:
    scope: str
    condition: str
    community_id: str | None
    language: str
    kb_version: str


@dataclass(frozen=True)
class SemanticCacheLookup:
    hit: bool
    response: str | None = None
    similarity: float = 0.0
    lookup_ms: int = 0
    embedding_ms: int = 0
    embedding_cache_hit: bool | None = None
    qdrant_ms: int = 0
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cacheType": "semantic_response",
            "scope": SEMANTIC_RESPONSE_CACHE_SCOPE,
            "hit": self.hit,
            "similarity": self.similarity,
            "threshold": settings.semantic_response_cache_threshold,
            "lookupMs": self.lookup_ms,
            "embeddingMs": self.embedding_ms,
            "embeddingCacheHit": self.embedding_cache_hit,
            "qdrantMs": self.qdrant_ms,
            "reason": self.reason,
        }


def is_cacheable(state: AgentState) -> bool:
    if not settings.semantic_response_cache_enabled:
        return False
    if state.intent not in CACHEABLE_INTENTS:
        return False
    if state.crisis or state.safety_metadata.get("redFlagCategory"):
        return False
    if state.request.recent_context or state.follow_up:
        return False
    if state.request.conversation_id:
        return False
    if _looks_personalized(state.request.message):
        return False
    return (
        "classify_intent_health_education_rule" in state.steps
        or (state.request.mode or "").strip().lower() == "health_education"
    )


def scope_for_state(state: AgentState) -> SemanticCacheScope | None:
    condition = infer_condition_scope(state.request.message, state.request.community_id)
    if not condition:
        return None
    kb_version = current_kb_version()
    if kb_version is None:
        # Without knowing which content an answer was written from, caching it is unsafe.
        return None
    return SemanticCacheScope(
        scope=SEMANTIC_RESPONSE_CACHE_SCOPE,
        condition=condition,
        community_id=state.request.community_id,
        language=SEMANTIC_RESPONSE_CACHE_LANGUAGE,
        kb_version=kb_version,
    )


def lookup_cached_response(
    *,
    query: str,
    scope: SemanticCacheScope,
) -> SemanticCacheLookup:
    started_at = time.perf_counter()
    clean_query = normalize_text(query)
    if not clean_query:
        return SemanticCacheLookup(hit=False, reason="empty_query")

    vector, embedding_ms, embedding_cache_hit = _cached_query_embedding(clean_query)
    qdrant_started_at = time.perf_counter()
    try:
        points = _search_cache_points(query_vector=vector, scope=scope, top_k=3)
        qdrant_ms = round((time.perf_counter() - qdrant_started_at) * 1000)
    except Exception as exc:
        return SemanticCacheLookup(
            hit=False,
            lookup_ms=round((time.perf_counter() - started_at) * 1000),
            embedding_ms=embedding_ms,
            embedding_cache_hit=embedding_cache_hit,
            qdrant_ms=round((time.perf_counter() - qdrant_started_at) * 1000),
            reason=f"{type(exc).__name__}:{str(exc)[:160]}",
        )

    now = datetime.now(timezone.utc)
    for point in points:
        payload = point.payload or {}
        similarity = float(getattr(point, "score", 0.0) or 0.0)
        if similarity < settings.semantic_response_cache_threshold:
            continue
        if _parse_utc(payload.get("expiresAt")) <= now:
            continue
        response = str(payload.get("response") or "")
        if not response:
            continue
        _increment_hit_count(point.id, payload)
        return SemanticCacheLookup(
            hit=True,
            response=response,
            similarity=round(similarity, 4),
            lookup_ms=round((time.perf_counter() - started_at) * 1000),
            embedding_ms=embedding_ms,
            embedding_cache_hit=embedding_cache_hit,
            qdrant_ms=qdrant_ms,
        )

    return SemanticCacheLookup(
        hit=False,
        lookup_ms=round((time.perf_counter() - started_at) * 1000),
        embedding_ms=embedding_ms,
        embedding_cache_hit=embedding_cache_hit,
        qdrant_ms=qdrant_ms,
        reason="miss",
    )


def write_cached_response(
    *,
    query: str,
    response: str,
    scope: SemanticCacheScope,
) -> None:
    clean_query = normalize_text(query)
    if not clean_query or not response.strip():
        return
    vector, _, _ = _cached_query_embedding(clean_query)
    ensure_collection(vector_size=len(vector))
    client = create_client()
    _, models = _qdrant_imports()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=settings.semantic_response_cache_ttl_seconds)
    client.upsert(
        collection_name=settings.qdrant_semantic_cache_collection,
        points=[
            models.PointStruct(
                id=_point_id(clean_query, scope),
                vector=list(vector),
                payload={
                    "queryText": clean_query,
                    "response": response,
                    "scope": scope.scope,
                    "condition": scope.condition,
                    "communityId": scope.community_id,
                    "language": scope.language,
                    "kbVersion": scope.kb_version,
                    "createdAt": now.isoformat(),
                    "expiresAt": expires_at.isoformat(),
                    "hitCount": 0,
                    "cacheVersion": SEMANTIC_RESPONSE_CACHE_VERSION,
                },
            )
        ],
    )


def purge_semantic_response_cache() -> None:
    client = create_client()
    if client.collection_exists(settings.qdrant_semantic_cache_collection):
        client.delete_collection(settings.qdrant_semantic_cache_collection)


def infer_condition_scope(message: str | None, community_id: str | None = None) -> str | None:
    community = normalize_text(community_id or "").lower()
    for condition, aliases in _CONDITION_ALIASES.items():
        if community and any(alias in community for alias in aliases):
            return condition

    text = normalize_text(message or "").lower()
    for condition, aliases in _CONDITION_ALIASES.items():
        if any(alias in text for alias in aliases):
            return condition
    return None


def ensure_collection(*, vector_size: int) -> None:
    client = create_client()
    _, models = _qdrant_imports()
    collection = settings.qdrant_semantic_cache_collection
    exists = client.collection_exists(collection)
    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
    _ensure_payload_indexes(client, collection)


def _cached_query_embedding(query: str) -> tuple[list[float], int, bool]:
    started_at = time.perf_counter()
    cache_key = f"semantic-response-embedding:v1:{_embedding_model_key()}:{sha256_hex(query)}"
    cached = QUERY_EMBEDDING_CACHE.get(cache_key)
    if cached is not None:
        return list(cached), round((time.perf_counter() - started_at) * 1000), True

    vector = list(embed_query(query))
    QUERY_EMBEDDING_CACHE.set(cache_key, tuple(vector), ttl_seconds=QUERY_EMBEDDING_TTL_SECONDS)
    return vector, round((time.perf_counter() - started_at) * 1000), False


def _search_cache_points(
    *,
    query_vector: list[float],
    scope: SemanticCacheScope,
    top_k: int,
) -> list[Any]:
    client = create_client()
    _, models = _qdrant_imports()
    collection = settings.qdrant_semantic_cache_collection
    if not client.collection_exists(collection):
        return []
    collection_size = _collection_vector_size(collection)
    if collection_size and len(query_vector) != collection_size:
        return []

    query_filter = models.Filter(
        must=[
            models.FieldCondition(key="scope", match=models.MatchValue(value=scope.scope)),
            models.FieldCondition(key="condition", match=models.MatchValue(value=scope.condition)),
            models.FieldCondition(key="language", match=models.MatchValue(value=scope.language)),
            models.FieldCondition(key="kbVersion", match=models.MatchValue(value=scope.kb_version)),
            models.FieldCondition(key="cacheVersion", match=models.MatchValue(value=SEMANTIC_RESPONSE_CACHE_VERSION)),
        ]
        + (
            [models.FieldCondition(key="communityId", match=models.MatchValue(value=scope.community_id))]
            if scope.community_id
            else []
        )
    )

    if hasattr(client, "search"):
        return client.search(
            collection_name=collection,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=PAYLOAD_FIELDS,
        )
    response = client.query_points(
        collection_name=collection,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=PAYLOAD_FIELDS,
    )
    return response.points


def _ensure_payload_indexes(client: Any, collection: str) -> None:
    _, models = _qdrant_imports()
    payload_schema = getattr(models, "PayloadSchemaType", None)
    keyword_schema = getattr(payload_schema, "KEYWORD", "keyword")
    datetime_schema = getattr(payload_schema, "DATETIME", "datetime")
    for field_name, field_schema in (
        ("scope", keyword_schema),
        ("condition", keyword_schema),
        ("communityId", keyword_schema),
        ("language", keyword_schema),
        ("kbVersion", keyword_schema),
        ("cacheVersion", keyword_schema),
        ("expiresAt", datetime_schema),
    ):
        try:
            client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=field_schema,
            )
        except Exception:
            continue


def _increment_hit_count(point_id: Any, payload: dict[str, Any]) -> None:
    try:
        client = create_client()
        client.set_payload(
            collection_name=settings.qdrant_semantic_cache_collection,
            payload={"hitCount": int(payload.get("hitCount") or 0) + 1},
            points=[point_id],
        )
    except Exception:
        return


def _collection_vector_size(collection: str) -> int | None:
    client = create_client()
    info = client.get_collection(collection)
    vectors_config = getattr(getattr(info, "config", None), "params", None)
    vectors_config = getattr(vectors_config, "vectors", None)
    return _extract_vector_size(vectors_config)


def _point_id(query: str, scope: SemanticCacheScope) -> str:
    raw = "|".join(
        [
            SEMANTIC_RESPONSE_CACHE_VERSION,
            scope.scope,
            scope.condition,
            scope.community_id or "",
            scope.language,
            scope.kb_version,
            sha256_hex(query),
        ]
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"peerliv-semantic-cache:{raw}"))


def _parse_utc(value: Any) -> datetime:
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def _embedding_model_key() -> str:
    deployment = (settings.azure_openai_embedding_deployment or "").strip()
    model = (settings.azure_openai_embedding_model or "").strip()
    return f"{deployment or 'embedding'}:{model or 'model'}"


def _looks_personalized(message: str | None) -> bool:
    text = normalize_text(message or "").lower()
    personal_markers = (
        " my ",
        " i ",
        " i'm ",
        " i am ",
        " me ",
        " mine ",
        " myself ",
        " my doctor ",
        " my medication ",
        " my test ",
        " my result ",
        " my symptoms ",
    )
    padded = f" {text} "
    return any(marker in padded for marker in personal_markers)
