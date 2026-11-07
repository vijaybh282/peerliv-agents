from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

AGENT = "health-nav"

ALLOWED_AGENT_STATUS = {"ok", "error", "fallback", "safety_route"}
ALLOWED_TOOL = {
    "qdrant_search",
    "embedding",
    "mcp_search",
    "sql_fallback",
    "trusted_retrieval",
    "peer_retrieval",
    "reranking",
    "semantic_response_cache",
}
ALLOWED_SEARCH_MODE = {
    "qdrant_semantic",
    "sql_fallback",
    "peer_search_only",
    "trusted_only",
    "dual_trusted_peer",
}
ALLOWED_SEARCH_STATUS = {"ok", "error", "fallback"}
ALLOWED_CACHE_TYPE = {
    "embedding",
    "search_result",
    "semantic_response_trusted_education",
    "semantic_response_generic_faq",
}
ALLOWED_CACHE_RESULT = {"hit", "miss"}
ALLOWED_TOKEN_TYPE = {"input", "output"}

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
except Exception:  # pragma: no cover - exercised only when optional deps are absent.
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

    class _Metric:
        def __init__(self, name: str, documentation: str, labelnames: tuple[str, ...] = (), **_: Any) -> None:
            self.name = name
            self.documentation = documentation
            self.labelnames = tuple(labelnames)
            self.values: dict[tuple[str, ...], float] = {}

        def labels(self, *values: str, **kwargs: str) -> "_Metric":
            if kwargs:
                values = tuple(str(kwargs[name]) for name in self.labelnames)
            clone = _Metric(self.name, self.documentation, self.labelnames)
            clone.values = self.values
            clone._label_values = tuple(str(value) for value in values)
            return clone

        def inc(self, amount: float = 1.0) -> None:
            key = getattr(self, "_label_values", ())
            self.values[key] = self.values.get(key, 0.0) + float(amount)

        def observe(self, amount: float) -> None:
            self.inc(float(amount))

    Counter = Histogram = _Metric  # type: ignore[assignment,misc]

    def generate_latest() -> bytes:  # type: ignore[no-redef]
        lines: list[str] = []
        for metric in _FALLBACK_METRICS:
            lines.append(f"# HELP {metric.name} {metric.documentation}")
            lines.append(f"# TYPE {metric.name} counter")
            for label_values, value in metric.values.items():
                if metric.labelnames:
                    labels = ",".join(
                        f'{name}="{label_values[index]}"'
                        for index, name in enumerate(metric.labelnames)
                    )
                    lines.append(f"{metric.name}{{{labels}}} {value}")
                else:
                    lines.append(f"{metric.name} {value}")
        return ("\n".join(lines) + "\n").encode("utf-8")


AGENT_REQ = Counter(
    "peerliv_agent_requests_total",
    "Health-nav agent requests by bounded status.",
    ("agent", "status"),
)
AGENT_LATENCY = Histogram(
    "peerliv_agent_request_duration_seconds",
    "Health-nav agent request latency in seconds.",
    ("agent",),
)
LLM_TOKENS = Counter(
    "peerliv_llm_tokens_total",
    "LLM token usage by agent, normalized model, and token type.",
    ("agent", "model", "type"),
)
LLM_COST = Counter(
    "peerliv_llm_cost_usd_total",
    "LLM cost in USD calculated by the shared FinOps utility.",
    ("agent", "model"),
)
LLM_ERRORS = Counter(
    "peerliv_llm_errors_total",
    "LLM errors by agent and normalized model.",
    ("agent", "model"),
)
LLM_COST_PRICING_MISSING = Counter(
    "peerliv_llm_cost_pricing_missing_total",
    "LLM calls with missing pricing by agent and normalized model.",
    ("agent", "model"),
)
NO_RESULT = Counter(
    "peerliv_no_result_total",
    "Health-nav requests that returned no search result.",
    ("agent",),
)
TOOL_LATENCY = Histogram(
    "peerliv_tool_duration_seconds",
    "Health-nav tool latency in seconds.",
    ("agent", "tool"),
)
SEARCH_REQUESTS = Counter(
    "peerliv_search_requests_total",
    "Health-nav search requests by bounded mode and status.",
    ("agent", "mode", "status"),
)
SEARCH_CACHE = Counter(
    "peerliv_search_cache_total",
    "Health-nav cache checks by bounded cache type and result.",
    ("agent", "cache_type", "result"),
)
CACHE_COST_SAVED = Counter(
    "peerliv_cache_cost_saved_usd_total",
    "Estimated LLM cost avoided by cache hits.",
    ("agent", "cache_type"),
)
CACHE_LATENCY_SAVED = Counter(
    "peerliv_cache_latency_saved_seconds_total",
    "Estimated latency avoided by cache hits.",
    ("agent", "cache_type"),
)

ANSWERS_SAMPLED = Counter(
    "peerliv_answers_sampled_total",
    "Answers marked for human review, by bounded reason (an answer with several reasons counts once for each).",
    ("agent", "reason"),
)

ANSWER_JUDGEMENTS = Counter(
    "peerliv_answer_judgements_total",
    "Sampled answers read by the judge model, by outcome: pass, review, fail, error or skipped.",
    ("agent", "outcome"),
)

PROMPT_SHIELD_RESULTS = Counter(
    "peerliv_prompt_shield_results_total",
    "Member messages sent to Prompt Shields, by outcome: attack, clean or unavailable.",
    ("agent", "outcome"),
)

_FALLBACK_METRICS = [
    AGENT_REQ,
    AGENT_LATENCY,
    LLM_TOKENS,
    LLM_COST,
    LLM_ERRORS,
    LLM_COST_PRICING_MISSING,
    NO_RESULT,
    TOOL_LATENCY,
    SEARCH_REQUESTS,
    SEARCH_CACHE,
    CACHE_COST_SAVED,
    CACHE_LATENCY_SAVED,
    ANSWERS_SAMPLED,
    ANSWER_JUDGEMENTS,
    PROMPT_SHIELD_RESULTS,
]


def metrics_response_body() -> bytes:
    return generate_latest()


def content_type() -> str:
    return CONTENT_TYPE_LATEST


def record_agent_success(result: Any, latency_ms: int) -> None:
    status = _agent_status(result)
    AGENT_REQ.labels(AGENT, status).inc()
    AGENT_LATENCY.labels(AGENT).observe(_seconds(latency_ms))

    if bool(getattr(result, "no_result", False)):
        NO_RESULT.labels(AGENT).inc()

    for detail in getattr(result, "tool_timing_details", []) or []:
        if isinstance(detail, dict):
            record_tool_detail(detail)

    if isinstance(getattr(result, "search_debug", None), dict):
        _record_search_debug(result.search_debug)
    if isinstance(getattr(result, "rag_diagnostics", None), dict):
        _record_rag_diagnostics(result.rag_diagnostics)

    for call in getattr(result, "llm_calls", []) or []:
        if isinstance(call, dict):
            _record_llm_call(call)


def record_sampling(reasons: Any) -> None:
    """Count an answer marked for review, once per reason. Reasons are a small fixed set."""
    for reason in reasons or ():
        ANSWERS_SAMPLED.labels(AGENT, str(reason)).inc()


def record_judgement(outcome: Any) -> None:
    """Count one judged answer. The outcome is one of a small fixed set; anything else is ignored."""
    if outcome in {"pass", "review", "fail", "error", "skipped"}:
        ANSWER_JUDGEMENTS.labels(AGENT, str(outcome)).inc()


def record_prompt_shield(outcome: Any) -> None:
    """Count one message sent to Prompt Shields. Anything outside the fixed set is ignored."""
    if outcome in {"attack", "clean", "unavailable"}:
        PROMPT_SHIELD_RESULTS.labels(AGENT, str(outcome)).inc()


def record_agent_error(latency_ms: int) -> None:
    AGENT_REQ.labels(AGENT, "error").inc()
    AGENT_LATENCY.labels(AGENT).observe(_seconds(latency_ms))


def record_tool_detail(detail: dict[str, Any]) -> None:
    duration_ms = _int_value(detail.get("durationMs"))
    tool_name = _tool_label(str(detail.get("toolName") or ""))
    if duration_ms > 0 and tool_name:
        TOOL_LATENCY.labels(AGENT, tool_name).observe(_seconds(duration_ms))

    metadata = detail.get("metadata") if isinstance(detail.get("metadata"), dict) else {}
    _observe_ms(metadata.get("embeddingMs"), "embedding")
    _observe_ms(metadata.get("qdrantSearchMs"), "qdrant_search")
    _observe_ms(metadata.get("sqlHydrationMs"), "sql_fallback")
    _record_cache("embedding", metadata.get("embeddingCacheHit"))
    _record_cache("search_result", metadata.get("cacheHit"))

    mode = _search_mode(metadata.get("searchMode") or detail.get("searchMode"))
    if mode:
        SEARCH_REQUESTS.labels(AGENT, mode, _search_status(detail.get("status"))).inc()


def _record_search_debug(search_debug: dict[str, Any]) -> None:
    mode = _search_mode(search_debug.get("searchMode") or search_debug.get("ragMode"))
    if mode:
        SEARCH_REQUESTS.labels(AGENT, mode, _search_status(search_debug.get("status"))).inc()


def _record_rag_diagnostics(rag: dict[str, Any]) -> None:
    mode = _search_mode(rag.get("ragMode"))
    if mode:
        SEARCH_REQUESTS.labels(AGENT, mode, "ok").inc()
    trusted = rag.get("trustedRetrieval") if isinstance(rag.get("trustedRetrieval"), dict) else {}
    peer = rag.get("peerRetrieval") if isinstance(rag.get("peerRetrieval"), dict) else {}
    reranking = rag.get("reranking") if isinstance(rag.get("reranking"), dict) else {}
    semantic_cache = rag.get("semanticCache") if isinstance(rag.get("semanticCache"), dict) else {}
    _observe_ms(trusted.get("qdrantMs"), "trusted_retrieval")
    _observe_ms(peer.get("qdrantMs"), "peer_retrieval")
    _observe_ms(reranking.get("durationMs"), "reranking")
    _record_semantic_cache(semantic_cache, rag)


def _record_llm_call(call: dict[str, Any]) -> None:
    model = _model_label(call)
    input_tokens = _int_value(call.get("promptTokens"))
    output_tokens = _int_value(call.get("completionTokens"))
    if input_tokens:
        LLM_TOKENS.labels(AGENT, model, "input").inc(input_tokens)
    if output_tokens:
        LLM_TOKENS.labels(AGENT, model, "output").inc(output_tokens)
    cost = _float_value(call.get("totalCostUsd"))
    if cost > 0:
        LLM_COST.labels(AGENT, model).inc(cost)
    if bool(call.get("costPricingMissing")):
        LLM_COST_PRICING_MISSING.labels(AGENT, model).inc()
        logger.warning("Prometheus LLM cost skipped because pricing is missing model=%s", model)
    if bool(call.get("failed")):
        LLM_ERRORS.labels(AGENT, model).inc()


def _agent_status(result: Any) -> str:
    if bool(getattr(result, "crisis", False)) or getattr(result, "intent", "") == "crisis_or_safety":
        return "safety_route"
    if getattr(result, "agent_name", "") == "FallbackHandler" or getattr(result, "resolution_reason", "") == "fallback":
        return "fallback"
    return "ok"


def _tool_label(tool_name: str) -> str | None:
    normalized = tool_name.strip().lower().replace("mcp:", "").replace("qdrant:", "")
    mapping = {
        "search_community_posts": "mcp_search",
        "search_posts": "mcp_search",
        "trusted_knowledge": "trusted_retrieval",
        "semantic_response_cache": "semantic_response_cache",
    }
    candidate = mapping.get(normalized, normalized)
    return candidate if candidate in ALLOWED_TOOL else None


def _search_mode(value: Any) -> str | None:
    candidate = str(value or "").strip()
    return candidate if candidate in ALLOWED_SEARCH_MODE else None


def _search_status(value: Any) -> str:
    candidate = str(value or "").strip().lower()
    if candidate in {"succeeded", "success", "ok", ""}:
        return "ok"
    if candidate in {"failed", "error", "timeout"}:
        return "error"
    if candidate == "fallback":
        return "fallback"
    return "error"


def _record_cache(cache_type: str, hit: Any) -> None:
    if cache_type not in ALLOWED_CACHE_TYPE or hit is None:
        return
    result = "hit" if bool(hit) else "miss"
    SEARCH_CACHE.labels(AGENT, cache_type, result).inc()


def _record_semantic_cache(cache: dict[str, Any], rag: dict[str, Any]) -> None:
    if not cache:
        return
    scope = str(cache.get("scope") or "").strip()
    cache_type = f"semantic_response_{scope}"
    _record_cache(cache_type, cache.get("hit"))
    if not bool(cache.get("hit")):
        return

    cost = rag.get("cost") if isinstance(rag.get("cost"), dict) else {}
    latency = rag.get("latency") if isinstance(rag.get("latency"), dict) else {}
    saved_cost = _float_value(cost.get("semanticCacheCostSavedUsd"))
    saved_latency_ms = _int_value(latency.get("semanticCacheLatencySavedMs"))
    if saved_cost > 0:
        CACHE_COST_SAVED.labels(AGENT, cache_type).inc(saved_cost)
    if saved_latency_ms > 0:
        CACHE_LATENCY_SAVED.labels(AGENT, cache_type).inc(_seconds(saved_latency_ms))


def _model_label(call: dict[str, Any]) -> str:
    model = str(
        call.get("normalizedModel")
        or call.get("model")
        or call.get("deployment")
        or "unknown"
    ).strip().lower()
    return model.replace(" ", "_")[:80] or "unknown"


def _observe_ms(value: Any, tool: str) -> None:
    if tool not in ALLOWED_TOOL:
        return
    ms = _int_value(value)
    if ms > 0:
        TOOL_LATENCY.labels(AGENT, tool).observe(_seconds(ms))


def _seconds(ms: int | float) -> float:
    return max(0.0, float(ms) / 1000.0)


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return max(0, int(value))
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0


def _float_value(value: Any) -> float:
    try:
        return max(0.0, float(value or 0))
    except (TypeError, ValueError):
        return 0.0
