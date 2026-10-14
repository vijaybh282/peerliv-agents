"""Optional second-stage reranker: ask the chat model to order the closest candidates.

Off by default (SEMANTIC_LLM_RERANK_ENABLED). It adds one model call to every search, so it is only
worth enabling if the retrieval benchmark (evals/retrieval) shows it beating the embedding order.
It only reorders: it never drops or invents a result, and any failure keeps the original order.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.plain_text import make_excerpt

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 300

_PROMPT = """You rank community posts for a health-support search.

Question: {query}

Candidate posts:
{candidates}

Order the posts from most to least useful for someone asking this question. A post is useful when
it is about what the question asks, not just when it shares words with it. Reply with only a JSON
array of the candidate numbers, best first, for example [3, 1, 2]. Include every number once."""


def build_prompt(query: str, results: Sequence[SemanticPostResult]) -> str:
    lines = [
        f"{index}. {result.title}: {make_excerpt(result.excerpt, _EXCERPT_CHARS)}"
        for index, result in enumerate(results, start=1)
    ]
    return _PROMPT.format(query=query.strip(), candidates="\n".join(lines))


def parse_order(text: str, count: int) -> list[int] | None:
    """Zero-based indexes in the model's order, or None when the reply cannot be trusted."""
    match = re.search(r"\[[^\[\]]*\]", text or "")
    if not match:
        return None
    try:
        values = json.loads(match.group(0))
    except ValueError:
        return None
    order: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        index = value - 1
        if 0 <= index < count and index not in order:
            order.append(index)
    return order or None


def llm_rerank(
    query: str,
    results: Sequence[SemanticPostResult],
    *,
    max_candidates: int,
    llm: Any = None,
) -> list[SemanticPostResult]:
    """Reorder the first ``max_candidates`` results; the rest keep their place after them."""
    if len(results) < 2 or max_candidates < 2:
        return list(results)

    head = list(results[:max_candidates])
    tail = list(results[max_candidates:])
    try:
        if llm is None:
            from app.services.llm import get_llm

            llm = get_llm(temperature=0)
        reply = llm.invoke(build_prompt(query, head))
        order = parse_order(str(getattr(reply, "content", reply)), len(head))
    except Exception:  # a ranking aid must never break search
        logger.warning("llm_rerank_failed", exc_info=True)
        return list(results)

    if order is None:
        return list(results)
    ranked = [head[index] for index in order]
    ranked.extend(item for index, item in enumerate(head) if index not in set(order))
    return ranked + tail
