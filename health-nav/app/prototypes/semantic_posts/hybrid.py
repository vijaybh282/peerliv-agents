from __future__ import annotations

from typing import Any


def _post_id(item: dict[str, Any]) -> str | None:
    value = item.get("postId")
    return str(value) if value is not None else None


def _merge_metadata(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key in (
        "title",
        "excerpt",
        "communityId",
        "communityName",
        "categoryId",
        "categoryName",
        "tags",
        "createdAt",
    ):
        value = incoming.get(key)
        if value in (None, "", []):
            continue

        if key == "excerpt":
            current_excerpt = str(existing.get("excerpt") or "")
            if len(str(value)) > len(current_excerpt):
                existing[key] = value
            continue

        existing.setdefault(key, value)


def hybrid_merge_results(
    *,
    current_results: list[dict[str, Any]],
    qdrant_results: list[dict[str, Any]],
    limit: int,
    rrf_k: int = 60,
    current_weight: float = 1.0,
    qdrant_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Merge current and Qdrant results using reciprocal rank fusion.

    Current search does not expose a comparable score, so rank-based fusion keeps
    the experiment understandable and avoids pretending the two scores mean the
    same thing.
    """

    merged: dict[str, dict[str, Any]] = {}

    def add_result(
        item: dict[str, Any],
        *,
        source: str,
        rank: int,
        weight: float,
    ) -> None:
        post_id = _post_id(item)
        if not post_id:
            return

        contribution = weight / (rrf_k + rank)
        if post_id not in merged:
            merged[post_id] = {
                "postId": post_id,
                "sources": [],
                "hybridScore": 0.0,
                "currentRank": None,
                "qdrantRank": None,
                "qdrantScore": None,
            }

        record = merged[post_id]
        if source not in record["sources"]:
            record["sources"].append(source)
        record["hybridScore"] += contribution
        record[f"{source}Rank"] = rank
        if source == "qdrant":
            record["qdrantScore"] = item.get("score")
        _merge_metadata(record, item)

    for rank, item in enumerate(current_results, start=1):
        add_result(item, source="current", rank=rank, weight=current_weight)

    for rank, item in enumerate(qdrant_results, start=1):
        add_result(item, source="qdrant", rank=rank, weight=qdrant_weight)

    results = sorted(
        merged.values(),
        key=lambda item: (
            float(item.get("hybridScore") or 0),
            "both" if len(item.get("sources", [])) == 2 else "",
            -(item.get("currentRank") or 10_000),
            float(item.get("qdrantScore") or 0),
        ),
        reverse=True,
    )

    for index, item in enumerate(results, start=1):
        item["hybridRank"] = index
        item["source"] = "both" if len(item["sources"]) == 2 else item["sources"][0]

    return results[:limit]
