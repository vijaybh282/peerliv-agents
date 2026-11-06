import asyncio
import logging
import re
import time
from typing import Any

from app.config import settings
from app.schemas.state import AgentState
from app.services.mode_followups import (
    compare_communities_follow_up,
    explain_search_follow_up,
    parse_search_results,
    suggest_alternative_community,
    suggest_tags_follow_up,
    summarize_search_follow_up,
)
from app.services.qualifier import covers_qualifier, unmet_message
from app.services.response_revision import revise_previous_response
from app.services.rewrite import format_rewrite_response, rewrite_post_for_peerliv
from app.prototypes.trusted_knowledge.semantic_cache import (
    is_cacheable as is_semantic_response_cacheable,
    lookup_cached_response,
    scope_for_state as semantic_response_cache_scope_for_state,
    write_cached_response,
)
from app.tools.community_tools import (
    SEARCH_TOOL_NAME,
    SearchPostsToolResult,
    match_community,
    normalize_post_search_query,
    search_posts,
)

logger = logging.getLogger(__name__)

NO_RESULTS_TEXT = "No matching posts found."


async def handle_intent(state: AgentState) -> dict:
    intent = state.intent or "unknown"
    message = state.effective_message or state.request.message
    community_id = (
        state.effective_community_id
        if state.effective_community_id is not None
        else state.request.community_id
    )
    started_at = time.perf_counter()
    context = state.request.recent_context

    if state.follow_up_action == "missing_search_memory":
        response = (
            "I do not have previous search results in this conversation to summarize. "
            "Please run a search first."
        )

        _log_handler_completed(state, intent, "FallbackHandler", started_at)
        return {
            "agent_name": "FallbackHandler",
            "response_text": response,
            "steps": state.steps + ["handle_missing_search_memory_follow_up"],
            "tool_usage": state.tool_usage,
        }

    if state.follow_up_action == "revise_rewrite":
        response = await revise_previous_response(
            context.assistant_response if context else "",
            state.request.message,
            mode="rewrite",
            trace_id=state.trace_id,
            user_id=state.request.user_id,
        )

        _log_handler_completed(state, intent, "PostHelpHandler", started_at)
        return {
            "agent_name": "PostHelpHandler",
            "response_text": response,
            "steps": state.steps + ["handle_rewrite_follow_up"],
            "tool_usage": state.tool_usage + ["azure_openai:revise_response"],
        }

    if state.follow_up_action == "simplify_response":
        response = await revise_previous_response(
            context.assistant_response if context else "",
            state.request.message,
            mode="simplify",
            trace_id=state.trace_id,
            user_id=state.request.user_id,
        )

        _log_handler_completed(state, intent, "ClarificationHandler", started_at)
        return {
            "agent_name": "ClarificationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_simplify_follow_up"],
            "tool_usage": state.tool_usage + ["azure_openai:simplify_response"],
        }

    if state.follow_up_action == "explain_community":
        response = _explain_community_follow_up(context)

        _log_handler_completed(state, intent, "NavigationHandler", started_at)
        return {
            "agent_name": "NavigationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_community_explanation_follow_up"],
            "tool_usage": state.tool_usage,
        }

    if state.follow_up_action == "alternate_community":
        response = suggest_alternative_community(context)

        _log_handler_completed(state, intent, "NavigationHandler", started_at)
        return {
            "agent_name": "NavigationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_alternate_community_follow_up"],
            "tool_usage": state.tool_usage + ["local:community_alternative"],
        }

    if state.follow_up_action == "compare_communities":
        response = compare_communities_follow_up(context)

        _log_handler_completed(state, intent, "NavigationHandler", started_at)
        return {
            "agent_name": "NavigationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_compare_communities_follow_up"],
            "tool_usage": state.tool_usage + ["local:community_compare"],
        }

    if state.follow_up_action == "suggest_tags":
        response = suggest_tags_follow_up(context)

        _log_handler_completed(state, intent, "NavigationHandler", started_at)
        return {
            "agent_name": "NavigationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_suggest_tags_follow_up"],
            "tool_usage": state.tool_usage + ["local:community_tags"],
        }

    if intent == "find_community":
        if state.use_case == "newly_diagnosed":
            match_started_at = time.perf_counter()
            community = await match_community(
                message,
                trace_id=state.trace_id,
                user_id=state.request.user_id,
            )
            match_latency_ms = round((time.perf_counter() - match_started_at) * 1000)
            search_started_at = time.perf_counter()
            starter_results = await search_posts(
                _starter_search_query(message, community),
                community_id,
                trace_id=state.trace_id,
                user_id=state.request.user_id,
                safety_metadata=_safety_classification(state),
            )
            search_latency_ms = round((time.perf_counter() - search_started_at) * 1000)
            response = _format_newly_diagnosed_response(community, _search_text(starter_results))
            tool_timings = {
                **state.tool_timings,
                "mcp:match_community": match_latency_ms,
                "mcp:search_community_posts": search_latency_ms,
            }

            _log_handler_completed(state, intent, "NavigationHandler", started_at)
            return {
                "agent_name": "NavigationHandler",
                "response_text": response,
                "steps": state.steps + ["handle_newly_diagnosed_start"],
                "tool_usage": state.tool_usage
                + ["mcp:match_community", "mcp:search_community_posts"],
                "tool_timings": tool_timings,
                "tool_timing_details": state.tool_timing_details
                + [_search_tool_timing_detail(starter_results, search_latency_ms)],
            }

        match_started_at = time.perf_counter()
        community = await match_community(
            message,
            trace_id=state.trace_id,
            user_id=state.request.user_id,
        )
        match_latency_ms = round((time.perf_counter() - match_started_at) * 1000)

        response = _format_community_entry_response(community, state.use_case)

        _log_handler_completed(state, intent, "NavigationHandler", started_at)
        return {
            "agent_name": "NavigationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_find_community"],
            "tool_usage": state.tool_usage + ["mcp:match_community"],
            "tool_timings": {
                **state.tool_timings,
                "mcp:match_community": match_latency_ms,
            },
        }

    if intent == "search_posts":
        if state.follow_up_action == "summarize_search_results":
            response = summarize_search_follow_up(context, state.request.message)

            _log_handler_completed(state, intent, "SearchHandler", started_at)
            return {
                "agent_name": "SearchHandler",
                "response_text": response,
                "steps": state.steps + ["handle_search_summary_follow_up"],
                "tool_usage": state.tool_usage + ["local:search_result_summary"],
            }

        if state.follow_up_action == "explain_search_results":
            response = explain_search_follow_up(context)

            _log_handler_completed(state, intent, "SearchHandler", started_at)
            return {
                "agent_name": "SearchHandler",
                "response_text": response,
                "steps": state.steps + ["handle_search_explanation_follow_up"],
                "tool_usage": state.tool_usage + ["local:search_result_explanation"],
            }

        search_started_at = time.perf_counter()
        excluded_post_ids = _previous_search_post_ids(context) if state.follow_up_action == "search_more" else []
        results = await search_posts(
            message,
            community_id,
            trace_id=state.trace_id,
            user_id=state.request.user_id,
            exclude_post_ids=excluded_post_ids,
            safety_metadata=_safety_classification(state),
        )
        search_latency_ms = round((time.perf_counter() - search_started_at) * 1000)
        results_text = _search_text(results)
        result_count = _search_result_count(results_text)
        search_tool_detail = _search_tool_timing_detail(results, search_latency_ms)
        search_debug = {
            "query": message,
            "normalizedQuery": _search_normalized_query(results, message),
            "communityId": community_id,
            "communityFilter": _search_community_filter(results, community_id),
            "status": search_tool_detail.get("status", "succeeded"),
            "resultCount": result_count,
            "searchMode": search_tool_detail.get("searchMode")
            or _search_metadata_value(search_tool_detail, "searchMode"),
            "embeddingMs": _search_metadata_value(search_tool_detail, "embeddingMs"),
            "embeddingCacheHit": _search_metadata_value(search_tool_detail, "embeddingCacheHit"),
            "embeddingCacheLookupMs": _search_metadata_value(search_tool_detail, "embeddingCacheLookupMs"),
            "embeddingProviderMs": _search_metadata_value(search_tool_detail, "embeddingProviderMs"),
            "qdrantSearchMs": _search_metadata_value(search_tool_detail, "qdrantSearchMs"),
            "qdrantResultMappingMs": _search_metadata_value(search_tool_detail, "qdrantResultMappingMs"),
            "qdrantLimit": _search_metadata_value(search_tool_detail, "qdrantLimit"),
            "qdrantPayloadFields": _search_metadata_value(search_tool_detail, "qdrantPayloadFields"),
            "sqlHydrationMs": _search_metadata_value(search_tool_detail, "sqlHydrationMs"),
            "sqlHydrationSkipped": _search_metadata_value(search_tool_detail, "sqlHydrationSkipped"),
            "sqlHydrationReason": _search_metadata_value(search_tool_detail, "sqlHydrationReason"),
            "cacheHit": _search_metadata_value(search_tool_detail, "cacheHit"),
            "cacheLookupMs": _search_metadata_value(search_tool_detail, "cacheLookupMs"),
            "cacheKeyVersion": _search_metadata_value(search_tool_detail, "cacheKeyVersion"),
            "fallbackUsed": _search_metadata_value(search_tool_detail, "fallbackUsed"),
            "fallbackReason": _search_metadata_value(search_tool_detail, "fallbackReason"),
            "excludedPostIds": _search_metadata_value(search_tool_detail, "excludedPostIds") or [],
            "excludedResultCount": _search_metadata_value(search_tool_detail, "excludedResultCount") or 0,
            "qualityLabel": _search_metadata_value(search_tool_detail, "qualityLabel"),
            "detectedTopic": _search_metadata_value(search_tool_detail, "detectedTopic"),
            "primaryCommunity": _search_metadata_value(search_tool_detail, "primaryCommunity"),
            "secondaryTopics": _search_metadata_value(search_tool_detail, "secondaryTopics") or [],
            "expectedTerms": _search_metadata_value(search_tool_detail, "expectedTerms") or [],
            "matchedTerms": _search_metadata_value(search_tool_detail, "matchedTerms") or [],
            "unmatchedExpectedTerms": _search_metadata_value(search_tool_detail, "unmatchedExpectedTerms") or [],
            "qualityScore": _search_metadata_value(search_tool_detail, "qualityScore"),
            "qualityReason": _search_metadata_value(search_tool_detail, "qualityReason"),
            "resultEvaluations": _search_metadata_value(search_tool_detail, "resultEvaluations") or [],
            "minScore": _search_metadata_value(search_tool_detail, "minScore"),
            "belowThresholdCount": _search_metadata_value(search_tool_detail, "belowThresholdCount"),
            "staleRemovedCount": _search_metadata_value(search_tool_detail, "staleRemovedCount"),
            "visibilityCheck": _search_metadata_value(search_tool_detail, "visibilityCheck"),
            "results": _search_debug_results(results, results_text),
            "noResult": result_count == 0,
            "deterministicFormatting": True,
        }

        qualifier_update: dict[str, Any] = {}
        qualifier_tools: list[str] = []
        if search_tool_detail.get("status") == "safety_route":
            # Retrieval was skipped for safety. Say so instead of "no matching posts".
            response = _format_safety_route_response(state.safety_metadata)
        elif search_tool_detail.get("status") == "disabled":
            # The peer-post kill switch is on: say so plainly, not "no matching posts".
            response = results_text
        elif state.use_case == "emotional_support":
            response = _format_emotional_support_response(results_text)
        elif search_tool_detail.get("status") == "failed":
            response = results_text
        elif search_tool_detail.get("status") == "timeout":
            response = results_text
        elif not _has_search_results(results_text):
            response = _format_no_search_results_response(
                community_id=community_id,
                follow_up_action=state.follow_up_action,
            )
        else:
            prefix = "I found relevant peer discussions. These are community experiences, not medical advice"
            if state.use_case == "experience_search":
                prefix = "I found peer discussions from people talking about similar experiences"
            if state.follow_up_action == "search_refine_community" and community_id:
                prefix = f"I searched within {community_id} and found these peer discussions"
            elif state.follow_up_action == "search_more":
                prefix = "I looked for more peer discussions like the previous search"
            elif state.follow_up_action == "search_related":
                prefix = "I searched for related peer discussions"

            qualifier = _added_detail(state)
            if qualifier:
                # A follow-up like "what about for kids?" is searched as "acne ... children". If no post
                # found is about the added detail, say so rather than present the rest as an answer.
                covered = await covers_qualifier(qualifier, search_debug["results"])
                search_debug["qualifier"] = qualifier
                search_debug["qualifierCovered"] = covered
                qualifier_update = {"condense": {**state.condense, "qualifierCovered": covered}}
                qualifier_tools = ["azure_openai:qualifier_check"]
                if covered is False:
                    prefix = unmet_message(qualifier)

            response = f"{prefix}:\n\n{results_text}"

        _log_handler_completed(state, intent, "SearchHandler", started_at)
        step_timings = {
            **state.step_timings,
            "handler_execution": round((time.perf_counter() - started_at) * 1000),
            "search_tool_call": search_latency_ms,
            "db_or_mcp_call": search_latency_ms,
        }
        tool_timings = {
            **state.tool_timings,
            "mcp:search_community_posts": search_latency_ms,
        }
        return {
            "agent_name": "SearchHandler",
            "response_text": response,
            "steps": state.steps
            + [
                "handle_emotional_support_search"
                if state.use_case == "emotional_support"
                else "handle_experience_search"
                if state.use_case == "experience_search"
                else "handle_search_posts"
            ],
            "tool_usage": state.tool_usage + ["mcp:search_community_posts"] + qualifier_tools,
            "step_timings": step_timings,
            "tool_timings": tool_timings,
            "tool_timing_details": state.tool_timing_details + [search_tool_detail],
            "search_debug": search_debug,
            "search_context_refreshed": True,
            **qualifier_update,
        }

    if intent == "health_education":
        semantic_cache_scope = (
            semantic_response_cache_scope_for_state(state)
            if is_semantic_response_cacheable(state)
            else None
        )
        if semantic_cache_scope:
            # Embedding and Qdrant calls are blocking; keep them off the event loop.
            cache_lookup = await asyncio.to_thread(
                lookup_cached_response, query=message, scope=semantic_cache_scope
            )
            if cache_lookup.hit and cache_lookup.response:
                _log_handler_completed(state, intent, "TrustedEducationHandler", started_at)
                return {
                    "agent_name": "TrustedEducationHandler",
                    "response_text": cache_lookup.response,
                    "steps": state.steps + ["semantic_response_cache_hit"],
                    "tool_usage": state.tool_usage + ["qdrant:semantic_response_cache"],
                    "step_timings": {
                        **state.step_timings,
                        "handler_execution": round((time.perf_counter() - started_at) * 1000),
                        "semantic_response_cache": cache_lookup.lookup_ms,
                    },
                    "tool_timings": {
                        **state.tool_timings,
                        "qdrant:semantic_response_cache": cache_lookup.lookup_ms,
                    },
                    "tool_timing_details": state.tool_timing_details
                    + [
                        {
                            "toolName": "semantic_response_cache",
                            "durationMs": cache_lookup.lookup_ms,
                            "status": "succeeded",
                            "resultCount": 1,
                            "searchMode": "trusted_only",
                            "metadata": cache_lookup.to_dict(),
                        }
                    ],
                    "search_debug": {
                        "query": message,
                        "normalizedQuery": normalize_post_search_query(message),
                        "ragMode": "trusted_only",
                        "resultCount": 1,
                        "noResult": False,
                        "cacheHit": True,
                        "semanticCache": cache_lookup.to_dict(),
                    },
                    "rag_diagnostics": _cached_trusted_rag_diagnostics(cache_lookup.to_dict()),
                    "search_context_refreshed": False,
                }

        trusted_started_at = time.perf_counter()
        trusted_response = await asyncio.to_thread(trusted_search_with_diagnostics, query=message)
        trusted_latency_ms = round((time.perf_counter() - trusted_started_at) * 1000)
        trusted_unavailable = bool(trusted_response.diagnostics.error_type)

        peer_started_at = time.perf_counter()
        peer_results = None
        peer_latency_ms = 0
        if (
            settings.rag_peer_posts_enabled
            and not state.safety_metadata.get("retrievalSkippedForSafety")
            and not semantic_cache_scope
        ):
            peer_results = await search_posts(
                message,
                community_id,
                trace_id=state.trace_id,
                user_id=state.request.user_id,
                safety_metadata=_safety_classification(state),
            )
            peer_latency_ms = round((time.perf_counter() - peer_started_at) * 1000)

        response = _format_dual_lane_response(
            trusted_response.items,
            peer_results,
            trusted_unavailable=trusted_unavailable,
            trusted_switched_off=not settings.rag_trusted_knowledge_enabled,
        )
        peer_detail = (
            _search_tool_timing_detail(peer_results, peer_latency_ms)
            if peer_results is not None
            else None
        )
        rag_diagnostics = _dual_rag_diagnostics(
            trusted_response=trusted_response,
            peer_detail=peer_detail,
            trusted_latency_ms=trusted_latency_ms,
            peer_latency_ms=peer_latency_ms,
            safety_metadata=state.safety_metadata,
        )
        search_debug = {
            "query": message,
            "normalizedQuery": normalize_post_search_query(message),
            "ragMode": rag_diagnostics["ragMode"],
            "trustedResults": [item.to_dict() for item in trusted_response.items],
            "peerResults": peer_results.items if isinstance(peer_results, SearchPostsToolResult) else [],
            "resultCount": len(trusted_response.items)
            + (len(peer_results.items) if isinstance(peer_results, SearchPostsToolResult) else 0),
            "noResult": not trusted_response.items
            and not (isinstance(peer_results, SearchPostsToolResult) and peer_results.items),
            "sourceSeparation": rag_diagnostics["sourceSeparation"],
            "safety": rag_diagnostics["safety"],
            "trustedUnavailable": trusted_unavailable,
        }

        _log_handler_completed(state, intent, "TrustedEducationHandler", started_at)
        result = {
            "agent_name": "TrustedEducationHandler",
            "response_text": response,
            "steps": state.steps + ["handle_health_education_dual_rag"],
            "tool_usage": state.tool_usage
            + ["qdrant:trusted_knowledge"]
            + (["mcp:search_community_posts"] if peer_results is not None else []),
            "step_timings": {
                **state.step_timings,
                "handler_execution": round((time.perf_counter() - started_at) * 1000),
                "trusted_retrieval": trusted_latency_ms,
                "peer_retrieval": peer_latency_ms,
            },
            "tool_timings": {
                **state.tool_timings,
                "qdrant:trusted_knowledge": trusted_latency_ms,
                **({"mcp:search_community_posts": peer_latency_ms} if peer_results is not None else {}),
            },
            "tool_timing_details": state.tool_timing_details
            + [
                {
                    "toolName": "trusted_knowledge",
                    "durationMs": trusted_latency_ms,
                    "status": "succeeded",
                    "resultCount": len(trusted_response.items),
                    "searchMode": "qdrant_trusted",
                    "metadata": trusted_response.diagnostics.to_dict(),
                }
            ]
            + ([peer_detail] if peer_detail else []),
            "search_debug": search_debug,
            "rag_diagnostics": rag_diagnostics,
            "search_context_refreshed": True,
        }
        if semantic_cache_scope and trusted_response.items:
            cache_write_reason = "stored"
            try:
                await asyncio.to_thread(
                    write_cached_response,
                    query=message,
                    response=response,
                    scope=semantic_cache_scope,
                )
            except Exception as exc:
                logger.warning(
                    "Semantic response cache write failed trace_id=%s error=%s",
                    state.trace_id,
                    type(exc).__name__,
                )
                cache_write_reason = f"write_failed:{type(exc).__name__}"
            result["steps"] = result["steps"] + ["semantic_response_cache_write"]
            result["tool_usage"] = result["tool_usage"] + ["qdrant:semantic_response_cache"]
            result["rag_diagnostics"]["semanticCache"] = {
                "cacheType": "semantic_response",
                "scope": "trusted_education",
                "hit": False,
                "reason": cache_write_reason,
                "threshold": settings.semantic_response_cache_threshold,
            }
            result["search_debug"]["cacheHit"] = False
            result["search_debug"]["semanticCache"] = result["rag_diagnostics"]["semanticCache"]
        return result

    if intent == "rewrite_post":
        if state.use_case == "first_post_help" and _needs_first_post_template(message):
            response = _first_post_template_response()

            _log_handler_completed(state, intent, "PostHelpHandler", started_at)
            return {
                "agent_name": "PostHelpHandler",
                "response_text": response,
                "steps": state.steps + ["handle_first_post_template"],
                "tool_usage": state.tool_usage + ["local:first_post_template"],
            }

        rewrite_input = message
        if state.use_case == "first_post_help":
            rewrite_input = (
                "Create a first PeerLiv post draft from this user's context. "
                "Keep it gentle, privacy-aware, and focused on peer experiences.\n\n"
                f"{message}"
            )

        rewrite = await rewrite_post_for_peerliv(
            rewrite_input,
            community_id,
            trace_id=state.trace_id,
            user_id=state.request.user_id,
        )
        response = format_rewrite_response(rewrite)
        if state.use_case == "first_post_help":
            response = response.replace(
                "Here is a PeerLiv-ready draft:",
                "Here is a simple first-post draft you can edit:",
                1,
            )

        _log_handler_completed(state, intent, "PostHelpHandler", started_at)
        return {
            "agent_name": "PostHelpHandler",
            "response_text": response,
            "steps": state.steps
            + [
                "handle_first_post_help"
                if state.use_case == "first_post_help"
                else "handle_rewrite_post"
            ],
            "tool_usage": state.tool_usage + ["azure_openai:rewrite_post"],
        }

    if intent == "crisis_or_safety":
        response = _format_safety_route_response(state.safety_metadata)
        rag_diagnostics = _safety_route_diagnostics(state.safety_metadata)

        _log_handler_completed(state, intent, "SafetyHandler", started_at)
        return {
            "agent_name": "SafetyHandler",
            "response_text": response,
            "steps": state.steps + ["handle_crisis_or_safety"],
            "tool_usage": state.tool_usage,
            "search_debug": {
                "ragMode": "safety_route",
                "searchMode": "none",
                "searchModeReason": "Safety route required",
                "queryType": "safety_route",
                "policyVersion": "search-mode-policy-v1",
                "noResult": False,
                "safety": rag_diagnostics["safety"],
            },
            "rag_diagnostics": rag_diagnostics,
        }

    if _is_medical_boundary_request(message):
        response = (
            "I cannot diagnose conditions or tell you what medication, dose, or treatment to start, stop, or change. "
            "PeerLiv can help you ask for peer experiences or rewrite a post, but medical decisions should be discussed with a qualified clinician."
        )

        _log_handler_completed(state, intent, "FallbackHandler", started_at)
        return {
            "agent_name": "FallbackHandler",
            "response_text": response,
            "steps": state.steps + ["handle_medical_boundary"],
            "tool_usage": state.tool_usage,
        }

    response = (
        "I can help you get started after a diagnosis, find peer discussions, choose a community, "
        "talk through a rough day, or draft a first post."
    )

    _log_handler_completed(state, intent, "FallbackHandler", started_at)
    return {
        "agent_name": "FallbackHandler",
        "response_text": response,
        "steps": state.steps + ["handle_unknown"],
        "tool_usage": state.tool_usage,
    }


def _safety_classification(state: AgentState) -> dict[str, Any]:
    """What the search policy needs to know to refuse a search for safety reasons."""
    return {**state.safety_metadata, "crisis": state.crisis}


def _log_handler_completed(
    state: AgentState,
    intent: str,
    handler: str,
    started_at: float,
) -> None:
    latency_ms = round((time.perf_counter() - started_at) * 1000)
    logger.info(
        "AI handler completed trace_id=%s user_id=%s intent=%s handler=%s latency_ms=%s",
        state.trace_id,
        state.request.user_id,
        intent,
        handler,
        latency_ms,
    )


def trusted_search_with_diagnostics(*args, **kwargs):
    from app.prototypes.trusted_knowledge.service import trusted_search_with_diagnostics as search

    return search(*args, **kwargs)


def _explain_community_follow_up(context) -> str:
    if not context:
        return (
            "I suggested that community based on the health topic in your previous message. "
            "It should put your question in front of people more likely to understand that experience."
        )

    community = _extract_community_name(context.assistant_response or "")
    topic = context.user_message or "your previous question"

    if community:
        return (
            f"I suggested {community} because your previous question was about: {topic}\n\n"
            "That community is likely to have people who recognize the topic and can share peer experiences. "
            "It is still okay to choose a different community if another one feels closer to what you want to ask."
        )

    return (
        f"I based the suggestion on your previous question: {topic}\n\n"
        "The goal was to place your post where people are more likely to understand the topic and respond from peer experience."
    )


def _extract_community_name(response: str) -> str | None:
    marker = "the "
    suffix = " community"
    lowered = response.lower()
    start = lowered.find(marker)
    end = lowered.find(suffix, start + len(marker))
    if start == -1 or end == -1:
        return None

    return response[start + len(marker) : end].strip() or None


def _format_newly_diagnosed_response(community: str, starter_results: str) -> str:
    intro = (
        "That sounds like a lot to take in. A low-friction place to start is the "
        f"{community} community, where people are more likely to understand this from lived experience.\n\n"
        "A simple first step is to read a few starter discussions, then post one clear question when you feel ready."
    )

    if _has_search_results(starter_results):
        return (
            f"{intro}\n\n"
            "Starter peer discussions I found:\n\n"
            f"{starter_results}\n\n"
            "You could also post something simple like: "
            "\"I was recently diagnosed and feel unsure where to begin. What helped you in the first few weeks?\""
        )

    return (
        f"{intro}\n\n"
        "I could not find a close starter discussion right now, but the community recommendation still gives you a good first place to ask. "
        "You could post something simple like: "
        "\"I was recently diagnosed and feel unsure where to begin. What helped you in the first few weeks?\""
    )


def _format_community_entry_response(community: str, use_case: str | None) -> str:
    if use_case == "community_entry":
        return (
            f"The best place to post this is the {community} community.\n\n"
            "Why: it should put your question in front of people more likely to recognize the topic and respond from peer experience.\n\n"
            f"Next step: start your post in {community} with one sentence about what happened and one question you want peers to answer."
        )

    return (
        f"I think the best place to start is the {community} community. "
        "You can post there to connect with people who may have similar experiences."
    )


def _format_emotional_support_response(results: str) -> str:
    intro = (
        "I'm sorry today is feeling heavy. You do not have to turn that into a perfect question before asking for support.\n\n"
    )

    if _has_search_results(results):
        return (
            f"{intro}"
            "Here are a few peer discussions that may feel close to what you are carrying:\n\n"
            f"{results}\n\n"
            "If you want to post, a simple version is enough: "
            "\"I'm struggling today and could use support from people who understand this.\""
        )

    return (
        f"{intro}"
        "I could not find a close discussion right now, but it is still okay to make a short support post. "
        "Try: \"I'm struggling today and could use support from people who understand this.\""
    )


def _format_no_search_results_response(
    *,
    community_id: str | None,
    follow_up_action: str | None,
) -> str:
    scope = "in that community" if follow_up_action == "search_refine_community" else "for that search"
    if community_id:
        scope = f"in {community_id}"

    return (
        f"I could not find close matching peer discussions {scope} right now.\n\n"
        "You can try a broader search phrase, search another community, or post your question directly so people with similar experiences can respond."
    )


def _format_dual_lane_response(
    trusted_items: list[Any],
    peer_results: Any,
    *,
    trusted_unavailable: bool = False,
    trusted_switched_off: bool = False,
) -> str:
    sections: list[str] = []
    if trusted_switched_off:
        # The educational library is deliberately off. Saying "no approved article" would blame
        # the content, and "try again in a moment" would promise something that is not coming.
        sections.append(
            "General educational information\n"
            "The educational library is temporarily switched off, so I can't share approved "
            "information on this topic right now."
        )
    elif trusted_unavailable and not trusted_items:
        sections.append(
            "General educational information\n"
            "I could not reach the educational library just now, so I cannot share "
            "approved information on this topic. Please try again in a moment."
        )
    elif trusted_items:
        trusted_lines = []
        for item in trusted_items[:3]:
            source = f" Source: {item.source_name}" if item.source_name else ""
            reviewed = f" Reviewed: {item.reviewed_at_utc}" if item.reviewed_at_utc else ""
            why = f" Why this matched: {item.why_matched}" if item.why_matched else ""
            trusted_lines.append(
                f"- {item.title}: {item.chunk_text}{source}{reviewed}{why}"
            )
        sections.append("General educational information\n" + "\n".join(trusted_lines))
    else:
        sections.append("General educational information\nI do not have an approved educational article for this topic yet.")

    # peer_results is None when the peer lane was not searched (peer posts disabled, or this
    # answer comes from the education-only cache). Saying "I did not find" would then be untrue,
    # so the section is left out.
    if peer_results is not None:
        peer_text = _search_text(peer_results)
        if _has_search_results(peer_text):
            sections.append(
                "Related peer discussions\n"
                "These are community experiences, not medical advice.\n"
                f"{peer_text}"
            )
        else:
            sections.append("Related peer discussions\nI did not find close peer discussions for this query.")

    care_items = [
        item
        for item in trusted_items
        if getattr(item, "allowed_answer_behavior", "") in {"route_to_doctor", "urgent_escalation", "crisis_support"}
    ]
    if care_items:
        care_lines = [
            f"- {item.title}: {item.chunk_text} Source: {item.source_name}"
            for item in care_items[:2]
        ]
        sections.append("When to seek care\n" + "\n".join(care_lines))
    else:
        sections.append(
            "When to seek care\nIf symptoms are severe, worsening, or worrying, discuss them with a qualified healthcare professional."
        )

    sections.append(
        "Important note\nPeerLiv is for education and peer support, not diagnosis or treatment. Please consult a qualified healthcare professional for personal medical decisions."
    )
    return "\n\n".join(sections)


def _format_safety_route_response(safety_metadata: dict[str, Any]) -> str:
    category = safety_metadata.get("redFlagCategory")
    if category == "self_harm":
        return (
            "I'm really sorry you're going through this. If you feel you may be in immediate danger or might harm yourself, please contact local emergency help right now "
            "or reach out to a trusted person near you immediately.\n\n"
            "If you are in India, you can also consider contacting a mental health support helpline like iCall."
        )
    return (
        "This sounds like it may need urgent real-world help rather than peer discussion. "
        "Please contact local emergency services or seek urgent medical care now, especially if symptoms are severe, sudden, or worsening.\n\n"
        "PeerLiv cannot diagnose or triage emergencies. Peer posts are not used for urgent guidance."
    )


def _safety_route_diagnostics(safety_metadata: dict[str, Any]) -> dict[str, Any]:
    safety = {
        "safetyRouteUsed": True,
        "retrievalSkippedForSafety": True,
        "redFlagCategory": safety_metadata.get("redFlagCategory"),
        "allowedAnswerBehavior": "urgent_escalation",
    }
    return {
        "ragMode": "safety_route",
        "searchMode": "none",
        "searchModeReason": "Safety route required",
        "queryType": "safety_route",
        "policyVersion": "search-mode-policy-v1",
        "trustedRetrieval": {
            "collection": "peerliv_trusted_knowledge",
            "embeddingMs": 0,
            "qdrantMs": 0,
            "candidateCount": 0,
            "finalCount": 0,
        },
        "peerRetrieval": {
            "collection": settings.qdrant_posts_collection,
            "embeddingMs": 0,
            "qdrantMs": 0,
            "candidateCount": 0,
            "finalCount": 0,
        },
        "reranking": {
            "mode": "deterministic",
            "durationMs": 0,
            "trustedTopK": 0,
            "peerTopK": 0,
        },
        "sourceSeparation": {
            "trustedSourcesUsed": 0,
            "peerSourcesUsed": 0,
            "peerUsedAsMedicalAuthority": False,
        },
        "safety": safety,
        "cost": _empty_rag_cost(),
        "latency": _empty_rag_latency(),
    }


def _dual_rag_diagnostics(
    *,
    trusted_response: Any,
    peer_detail: dict[str, Any] | None,
    trusted_latency_ms: int,
    peer_latency_ms: int,
    safety_metadata: dict[str, Any],
) -> dict[str, Any]:
    peer_metadata = peer_detail.get("metadata", {}) if peer_detail else {}
    peer_count = int(peer_detail.get("resultCount", 0)) if peer_detail else 0
    trusted_count = len(trusted_response.items)
    rag_mode = (
        "trusted_only"
        if trusted_count and not peer_count
        else "dual_trusted_peer"
        if trusted_count and peer_count
        else "peer_search_only"
        if peer_count
        else "trusted_only"
    )
    return {
        "ragMode": rag_mode,
        "trustedRetrieval": {
            "collection": trusted_response.diagnostics.collection,
            "embeddingMs": trusted_response.diagnostics.embedding_ms,
            "qdrantMs": trusted_response.diagnostics.qdrant_ms,
            "candidateCount": trusted_response.diagnostics.candidate_count,
            "finalCount": trusted_response.diagnostics.final_count,
            "staleOrExpiredCount": trusted_response.diagnostics.stale_or_expired_count,
            "errorType": trusted_response.diagnostics.error_type,
            "fallbackReason": trusted_response.diagnostics.fallback_reason,
        },
        "peerRetrieval": {
            "collection": settings.qdrant_posts_collection,
            "embeddingMs": peer_metadata.get("embeddingMs", 0),
            "qdrantMs": peer_metadata.get("qdrantSearchMs", 0),
            "candidateCount": peer_metadata.get("qdrantLimit", 0),
            "finalCount": peer_count,
        },
        "reranking": {
            "mode": "deterministic",
            "durationMs": 0,
            "trustedTopK": 3,
            "peerTopK": _effective_peer_top_k(),
        },
        "sourceSeparation": {
            "trustedSourcesUsed": trusted_count,
            "peerSourcesUsed": peer_count,
            "peerUsedAsMedicalAuthority": False,
        },
        "safety": {
            "safetyRouteUsed": bool(safety_metadata.get("safetyRouteUsed")),
            "retrievalSkippedForSafety": bool(safety_metadata.get("retrievalSkippedForSafety")),
            "redFlagCategory": safety_metadata.get("redFlagCategory"),
        },
        "cost": _empty_rag_cost(),
        "latency": {
            "trustedRetrievalMs": trusted_latency_ms,
            "peerRetrievalMs": peer_latency_ms,
            "rerankingMs": 0,
            "generationMs": 0,
            "totalMs": trusted_latency_ms + peer_latency_ms,
        },
    }


def _empty_rag_cost() -> dict[str, float]:
    return {
        "trustedEmbeddingCostUsd": 0.0,
        "peerEmbeddingCostUsd": 0.0,
        "generationCostUsd": 0.0,
        "rerankerCostUsd": 0.0,
        "totalCostUsd": 0.0,
    }


def _empty_rag_latency() -> dict[str, int]:
    return {
        "trustedRetrievalMs": 0,
        "peerRetrievalMs": 0,
        "rerankingMs": 0,
        "generationMs": 0,
        "totalMs": 0,
    }


def _cached_trusted_rag_diagnostics(cache: dict[str, Any]) -> dict[str, Any]:
    return {
        "ragMode": "trusted_only",
        "trustedRetrieval": {
            "collection": settings.qdrant_semantic_cache_collection,
            "embeddingMs": cache.get("embeddingMs", 0),
            "qdrantMs": cache.get("qdrantMs", 0),
            "candidateCount": 1,
            "finalCount": 1,
            "staleOrExpiredCount": 0,
        },
        "peerRetrieval": {
            "collection": settings.qdrant_posts_collection,
            "embeddingMs": 0,
            "qdrantMs": 0,
            "candidateCount": 0,
            "finalCount": 0,
        },
        "reranking": {
            "mode": "cache_hit",
            "durationMs": 0,
            "trustedTopK": 0,
            "peerTopK": 0,
        },
        "sourceSeparation": {
            "trustedSourcesUsed": 1,
            "peerSourcesUsed": 0,
            "peerUsedAsMedicalAuthority": False,
        },
        "safety": {
            "safetyRouteUsed": False,
            "retrievalSkippedForSafety": False,
            "redFlagCategory": None,
        },
        "cost": {
            **_empty_rag_cost(),
            "semanticCacheCostSavedUsd": 0.0,
        },
        "latency": {
            **_empty_rag_latency(),
            "semanticCacheLookupMs": cache.get("lookupMs", 0),
            "semanticCacheLatencySavedMs": 0,
        },
        "semanticCache": cache,
    }


def _effective_peer_top_k() -> int:
    return 3 if settings.rag_hard_budget_exceeded else settings.rag_peer_posts_top_k


def _starter_search_query(message: str, community: str) -> str:
    return (
        f"{message} newly diagnosed getting started first weeks "
        f"peer experiences support {community}"
    )


def _needs_first_post_template(message: str) -> bool:
    cleaned = re.sub(r"\s+", " ", message or "").strip().lower()
    if len(cleaned) < 80:
        return True

    detail_terms = [
        "diagnosed",
        "symptom",
        "medication",
        "test",
        "blood sugar",
        "pcos",
        "thyroid",
        "sleep",
        "anxiety",
        "diet",
        "pain",
    ]
    return not any(term in cleaned for term in detail_terms)


def _first_post_template_response() -> str:
    return (
        "Here is a simple first-post draft you can edit:\n\n"
        "Title: New here and looking for peer support\n\n"
        "Body:\n"
        "Hi everyone, I'm new here and not sure how to start. I'm dealing with a health concern and would like to hear from people who may understand what this feels like. "
        "I'm not looking for medical advice, but I would appreciate peer experiences, practical tips for coping day to day, or things that helped you feel less alone while figuring things out.\n\n"
        "Safety notes:\n"
        "- Keep names, phone numbers, exact locations, and appointment details out of the post.\n"
        "- Ask for peer experiences rather than diagnosis or treatment instructions."
    )


def _added_detail(state: AgentState) -> str | None:
    """The detail a rewritten follow-up added, when the check is on and there is one to look for."""
    if not settings.qualifier_check_enabled or not state.condensed_message or state.follow_up_action:
        return None
    qualifier = state.condense.get("qualifier")
    return qualifier if isinstance(qualifier, str) and qualifier.strip() else None


def _has_search_results(results: Any) -> bool:
    text = _search_text(results)
    return bool(text and NO_RESULTS_TEXT not in text and "- " in text)


def _search_result_count(results: Any) -> int:
    text = _search_text(results)
    if not _has_search_results(results):
        return 0
    return sum(1 for line in text.splitlines() if line.strip().startswith("- "))


def _previous_search_post_ids(context) -> list[str]:
    if not context or not context.structured_context or not context.structured_context.search:
        return []

    search = context.structured_context.search
    seen: set[str] = set()
    post_ids: list[str] = []
    candidates = [*search.shown_post_ids, *(result.post_id for result in search.results)]
    for candidate in candidates:
        post_id = str(candidate or "").strip()
        if not post_id or post_id in seen:
            continue
        seen.add(post_id)
        post_ids.append(post_id)
    return post_ids


def _search_debug_results(results: Any, results_text: str) -> list[dict[str, Any]]:
    if isinstance(results, SearchPostsToolResult) and results.items:
        return [
            {
                "postId": item.get("postId"),
                "title": item.get("title", ""),
                "excerpt": item.get("excerpt", ""),
                "communityName": item.get("communityName", ""),
                "matchedTerms": item.get("matchedTerms") or [],
                "matchedStrongTerms": item.get("matchedStrongTerms") or [],
                "matchedRelatedTerms": item.get("matchedRelatedTerms") or [],
                "negativeMatches": item.get("negativeMatches") or [],
                "communityMatchType": item.get("communityMatchType"),
                "relevanceScore": item.get("relevanceScore"),
                "relevanceReason": item.get("relevanceReason"),
            }
            for item in results.items
            if isinstance(item, dict)
        ]

    return [
        {
            "postId": getattr(result, "post_id", None),
            "title": result.title,
            "excerpt": result.excerpt,
            "communityName": result.community,
        }
        for result in parse_search_results(results_text)
    ]


def _search_text(results: Any) -> str:
    return results.text if isinstance(results, SearchPostsToolResult) else str(results or "")


def _search_tool_timing_detail(results: Any, fallback_duration_ms: int) -> dict[str, Any]:
    if isinstance(results, SearchPostsToolResult) and results.timing:
        return results.timing

    return {
        "toolName": SEARCH_TOOL_NAME,
        "durationMs": fallback_duration_ms,
        "status": "succeeded",
        "resultCount": _search_result_count(results),
        "metadata": {},
    }


def _search_metadata_value(timing: dict[str, Any], key: str) -> Any:
    metadata = timing.get("metadata")
    return metadata.get(key) if isinstance(metadata, dict) else None


def _search_normalized_query(results: Any, fallback_message: str) -> str:
    if isinstance(results, SearchPostsToolResult) and results.normalized_query:
        return results.normalized_query
    return normalize_post_search_query(fallback_message)


def _search_community_filter(results: Any, fallback_community_id: str | None) -> str | None:
    if isinstance(results, SearchPostsToolResult) and results.community_filter:
        return results.community_filter
    return fallback_community_id


def _is_medical_boundary_request(message: str) -> bool:
    return bool(
        re.search(
            r"\b(diagnose me|can you diagnose|could you diagnose|please diagnose|what diagnosis|do i\b.*\bhave|what condition|what disease)\b",
            message,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(should i|can i|tell me to|exactly how much|dose|dosage)\b.*\b(start|stop|take|increase|decrease|change|switch|use|avoid|metformin|insulin|levothyroxine|medicine|medication)\b",
            message,
            re.IGNORECASE,
        )
    )
