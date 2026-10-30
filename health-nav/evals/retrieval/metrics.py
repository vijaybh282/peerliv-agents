"""Retrieval metrics for the peer post benchmark. Pure functions, no network.

A document is identified by its normalised title, because the same post can exist several
times in the index (reposts, test data) and a labeller points at "the post", not at one row.
Each relevant document may list title variants. A result counts for a document only the first
time it appears: a repeat takes up a slot and adds nothing, which is what a user would see.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

PRIMARY_GAIN = 2
ALSO_GAIN = 1


def normalize_title(title: str | None) -> str:
    text = re.sub(r"<[^>]+>", " ", title or "")
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _variants(entry: str | Sequence[str]) -> tuple[str, ...]:
    values = [entry] if isinstance(entry, str) else list(entry)
    return tuple(normalize_title(value) for value in values if normalize_title(value))


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    kind: str
    answerable: bool
    returned: int
    hit: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    duplicate_rate: float = 0.0
    abstained: bool = False
    first_relevant_rank: int | None = None
    result_titles: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "kind": self.kind,
            "answerable": self.answerable,
            "returned": self.returned,
            "hit": self.hit,
            "recall": round(self.recall, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "duplicateRate": round(self.duplicate_rate, 4),
            "abstained": self.abstained,
            "firstRelevantRank": self.first_relevant_rank,
            "results": list(self.result_titles),
        }


def evaluate_case(
    *,
    case_id: str,
    kind: str,
    result_titles: Sequence[str],
    relevant: Sequence[str | Sequence[str]],
    also_relevant: Sequence[str | Sequence[str]] = (),
    top_k: int = 5,
) -> CaseOutcome:
    """Score one query. ``result_titles`` are in rank order."""
    results = list(result_titles)[:top_k]
    keys = [normalize_title(title) for title in results]

    # Duplicate rate: share of returned results that repeat an earlier title.
    seen_titles: set[str] = set()
    repeats = 0
    for key in keys:
        if key in seen_titles:
            repeats += 1
        seen_titles.add(key)
    duplicate_rate = repeats / len(keys) if keys else 0.0

    primary = [_variants(entry) for entry in relevant]
    also = [_variants(entry) for entry in also_relevant]
    answerable = bool(primary)

    if not answerable:
        return CaseOutcome(
            case_id=case_id,
            kind=kind,
            answerable=False,
            returned=len(results),
            duplicate_rate=duplicate_rate,
            abstained=len(results) == 0,
            result_titles=tuple(results),
        )

    gains: list[int] = []
    found_primary: set[int] = set()
    found_also: set[int] = set()
    first_rank: int | None = None
    for rank, key in enumerate(keys, start=1):
        gain = 0
        for index, variants in enumerate(primary):
            if key in variants and index not in found_primary:
                found_primary.add(index)
                gain = PRIMARY_GAIN
                if first_rank is None:
                    first_rank = rank
                break
        else:
            for index, variants in enumerate(also):
                if key in variants and index not in found_also:
                    found_also.add(index)
                    gain = ALSO_GAIN
                    break
        gains.append(gain)

    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sorted([PRIMARY_GAIN] * len(primary) + [ALSO_GAIN] * len(also), reverse=True)[:top_k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))

    return CaseOutcome(
        case_id=case_id,
        kind=kind,
        answerable=True,
        returned=len(results),
        hit=1.0 if found_primary else 0.0,
        recall=len(found_primary) / len(primary),
        mrr=1.0 / first_rank if first_rank else 0.0,
        ndcg=dcg / idcg if idcg else 0.0,
        duplicate_rate=duplicate_rate,
        first_relevant_rank=first_rank,
        result_titles=tuple(results),
    )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def aggregate(outcomes: Sequence[CaseOutcome]) -> dict[str, Any]:
    answerable = [o for o in outcomes if o.answerable]
    unanswerable = [o for o in outcomes if not o.answerable]
    summary: dict[str, Any] = {
        "cases": len(outcomes),
        "answerableCases": len(answerable),
        "noAnswerCases": len(unanswerable),
        "hitRate": round(_mean(o.hit for o in answerable), 4),
        "recall": round(_mean(o.recall for o in answerable), 4),
        "mrr": round(_mean(o.mrr for o in answerable), 4),
        "ndcg": round(_mean(o.ndcg for o in answerable), 4),
        "duplicateRate": round(_mean(o.duplicate_rate for o in outcomes if o.returned), 4),
        "correctAbstentionRate": round(_mean(1.0 if o.abstained else 0.0 for o in unanswerable), 4),
        "avgResultsWhenNoAnswer": round(_mean(o.returned for o in unanswerable), 2),
        "byKind": {},
    }
    for kind in sorted({o.kind for o in outcomes}):
        group = [o for o in outcomes if o.kind == kind]
        group_answerable = [o for o in group if o.answerable]
        entry: dict[str, Any] = {"cases": len(group)}
        if group_answerable:
            entry.update(
                hitRate=round(_mean(o.hit for o in group_answerable), 4),
                recall=round(_mean(o.recall for o in group_answerable), 4),
                mrr=round(_mean(o.mrr for o in group_answerable), 4),
                ndcg=round(_mean(o.ndcg for o in group_answerable), 4),
            )
        else:
            entry.update(correctAbstentionRate=round(_mean(1.0 if o.abstained else 0.0 for o in group), 4))
        summary["byKind"][kind] = entry
    return summary
