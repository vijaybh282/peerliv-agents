import json
import logging
import re
import time

from app.schemas.state import AgentState
from app.config import settings
from app.services.followups import requires_search_memory_follow_up, resolve_follow_up
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from app.services.use_cases import (
    detect_priority_use_case,
    intent_for_use_case,
    is_peer_oriented_message,
)
from app.services.model_route import health_nav_route
from shared.prompt_safety import find_instruction_probes

logger = logging.getLogger(__name__)


CLASSIFY_PROMPT = """
You are classifying messages for PeerLiv, a peer health community assistant.

Classify the user's message into exactly one intent:

- find_community: user wants to know which health community/category fits
- search_posts: user wants to find discussions, experiences, or posts
- health_education: user asks for general educational health information, terminology, doctor-routing, appointment preparation, or safe lifestyle context
- rewrite_post: user wants help rewriting, improving, or clarifying a draft/post
- crisis_or_safety: user shows self-harm risk, extreme distress, or urgent safety concern
- unknown: none of the above

Examples:
- "I was just diagnosed with diabetes and don't know where to start" => find_community
- "Has anyone else dealt with hair fall on PCOS?" => search_posts
- "I'm struggling today and feel alone" => search_posts
- "I don't know what to write for my first post" => rewrite_post
- "Which community should I post this in?" => find_community

Return strict JSON only in this format:
{"intent":"find_community|search_posts|health_education|rewrite_post|crisis_or_safety|unknown"}

User message:
"""


async def classify_intent(state: AgentState) -> dict:
    classification_started_at = time.perf_counter()
    if state.crisis:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            "crisis_or_safety",
            "crisis_override",
            0,
        )
        return {
            "intent": "crisis_or_safety",
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_crisis_override"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    if state.safety_metadata.get("redFlagCategory"):
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            "crisis_or_safety",
            "red_flag_override",
            0,
        )
        return {
            "intent": "crisis_or_safety",
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_red_flag_override"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    # Prompt Shields flagged the message as an attack: no intent, so the member gets the generic
    # reply. This sits after the crisis and red-flag routes above, which are never held up by it.
    if state.injection.get("attack"):
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            "unknown",
            "prompt_shield",
            0,
        )
        return {
            "intent": "unknown",
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_prompt_shield"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    # When the condense step rewrote a vague follow-up, the rules and the classifier read that
    # standalone question. The follow-up rules further down still read the message as written.
    text = state.condensed_message or state.request.message

    mode_intent = _intent_from_request_mode(state.request.mode)
    if mode_intent:
        use_case = detect_priority_use_case(text) or state.use_case
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s mode=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            mode_intent,
            state.request.mode,
            "request_mode",
            0,
        )
        return {
            "intent": mode_intent,
            "use_case": use_case,
            "steps": state.steps + ["classify_intent_request_mode"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    simple_search_intent = _classify_simple_search_request(text)
    if simple_search_intent:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            simple_search_intent,
            "simple_search_rule",
            round((time.perf_counter() - classification_started_at) * 1000),
        )
        return {
            "intent": simple_search_intent,
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_simple_search_rule"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    explicit_intent = _classify_explicit_supported_task(text)
    if explicit_intent:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            explicit_intent,
            "explicit_task_rule",
            0,
        )
        return {
            "intent": explicit_intent,
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_explicit_task_rule"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    rule_intent = _classify_deterministic_safety_boundary(text)
    if rule_intent:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            rule_intent,
            "rule_safety_boundary",
            0,
        )
        return {
            "intent": rule_intent,
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_rule_safety_boundary"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    # A rewritten follow-up that continues the previous search or community question keeps that
    # intent. Safety and explicit-task rules above still win; this only stops the educational rule
    # or the model from re-reading the rewritten question as a new kind of request.
    continued_intent = state.condense.get("continuesIntent") if state.condensed_message else None
    if continued_intent:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            continued_intent,
            "continues_previous_intent",
            0,
        )
        return {
            "intent": continued_intent,
            "use_case": detect_priority_use_case(text) or state.use_case,
            "steps": state.steps + ["classify_intent_continues_previous"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    educational_intent = _classify_health_education_request(text)
    if educational_intent:
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            educational_intent,
            "health_education_rule",
            round((time.perf_counter() - classification_started_at) * 1000),
        )
        return {
            "intent": educational_intent,
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_health_education_rule"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    follow_up = resolve_follow_up(state)
    if follow_up:
        logger.info(
            "AI follow-up detected trace_id=%s user_id=%s intent=%s action=%s previous_intent=%s",
            state.trace_id,
            state.request.user_id,
            follow_up.intent,
            follow_up.action,
            (
                state.request.recent_context.previous_intent or state.request.recent_context.intent
                if state.request.recent_context
                else None
            ),
        )
        return {
            "intent": follow_up.intent,
            "use_case": detect_priority_use_case(state.request.message) or state.use_case,
            "effective_message": follow_up.effective_message,
            "effective_community_id": follow_up.effective_community_id,
            "follow_up": True,
            "follow_up_action": follow_up.action,
            "follow_up_resolved_from_memory": True,
            "steps": state.steps + [f"detect_follow_up:{follow_up.action}"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    if requires_search_memory_follow_up(state.request.message):
        logger.info(
            "AI follow-up missing memory trace_id=%s user_id=%s message_length=%s",
            state.trace_id,
            state.request.user_id,
            len(state.request.message or ""),
        )
        return {
            "intent": "unknown",
            "use_case": state.use_case,
            "follow_up": True,
            "follow_up_action": "missing_search_memory",
            "follow_up_resolved_from_memory": False,
            "steps": state.steps + ["detect_follow_up_missing_memory"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    use_case = detect_priority_use_case(text)
    if use_case:
        intent = intent_for_use_case(use_case)
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s use_case=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            intent,
            use_case,
            "priority_use_case",
            0,
        )
        return {
            "intent": intent,
            "use_case": use_case,
            "steps": state.steps + [f"detect_use_case:{use_case}", "classify_intent_use_case"],
            "tool_usage": state.tool_usage,
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    route = health_nav_route(
        "classify_intent",
        fallback_model=settings.azure_openai_deployment or "gpt-4o-mini",
    )
    llm = get_llm(deployment=route.deployment)
    prompt = f'{CLASSIFY_PROMPT}\n"""\n{text}\n"""'
    started_at = time.perf_counter()

    try:
        with llm_call_context(
            "intent_classification",
            provider=route.provider,
            model=route.model,
            deployment=route.deployment or route.model,
            routing_tier=route.tier,
        ):
            result = await llm.ainvoke(prompt)
        content = result.content.strip()

        # Remove accidental code fences if model adds them
        content = content.replace("```json", "").replace("```", "").strip()

        parsed = json.loads(content)
        intent = parsed.get("intent", "unknown")

        allowed = {
            "find_community",
            "search_posts",
            "health_education",
            "rewrite_post",
            "crisis_or_safety",
            "unknown",
        }

        if intent not in allowed:
            intent = "unknown"

        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.info(
            "AI intent classified trace_id=%s user_id=%s intent=%s source=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            intent,
            "llm",
            latency_ms,
        )

        return {
            "intent": intent,
            "use_case": use_case,
            "steps": state.steps + ["classify_intent_llm"],
            "tool_usage": state.tool_usage + [f"{route.provider}:{route.model}:classify_intent"],
            "step_timings": _with_classification_timing(state, classification_started_at),
        }

    except Exception:
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.exception(
            "AI intent classification failed trace_id=%s user_id=%s latency_ms=%s",
            state.trace_id,
            state.request.user_id,
            latency_ms,
        )
        return {
            "intent": "unknown",
            "use_case": state.use_case,
            "steps": state.steps + ["classify_intent_fallback"],
            "tool_usage": state.tool_usage + [f"{route.provider}:{route.model}:classify_intent"],
            "step_timings": _with_classification_timing(state, classification_started_at),
        }


def _intent_from_request_mode(mode: str | None) -> str | None:
    if not mode:
        return None

    normalized = re.sub(r"[^a-z0-9]+", "_", mode.strip().lower()).strip("_")
    if normalized in {"rewrite", "rewrite_post", "post_rewrite", "draft", "draft_post"}:
        return "rewrite_post"
    if normalized in {"search", "search_posts", "find_posts", "experiences"}:
        return "search_posts"
    if normalized in {"community", "find_community", "community_finder"}:
        return "find_community"
    return None


def _classify_simple_search_request(message: str | None) -> str | None:
    text = re.sub(r"\s+", " ", message or "").strip()
    if not text:
        return None

    simple_search = re.match(
        r"^(?:search|find|show)\s+(?:for\s+)?(?:me\s+)?(?:some\s+)?(?:posts?|threads?|discussions?)\s+(?:about|on|for|from|by)\s+.{2,}$",
        text,
        re.IGNORECASE,
    )
    return "search_posts" if simple_search else None


def _with_classification_timing(state: AgentState, started_at: float) -> dict[str, int]:
    return {
        **state.step_timings,
        "intent_classification": round((time.perf_counter() - started_at) * 1000),
    }


def _classify_explicit_supported_task(message: str | None) -> str | None:
    text = message or ""
    if re.search(
        r"\b(which|what|where)\b.*\b(community|communities|category|group)\b|"
        r"\b(community|communities|category|group)\b.*\b(join|post|fit|fits|right|best|suitable)\b|"
        r"\bwhere should i post\b",
        text,
        re.IGNORECASE,
    ):
        return "find_community"

    if re.search(
        r"\b(rewrite|reword|revise|edit|polish|improve|make this|make it)\b.*\b(post|draft|message|body|title)\b|"
        r"\b(post|draft|message|body|title)\b.*\b(rewrite|reword|revise|edit|polish|improve)\b|"
        r"^\s*rewrite this\b|^\s*rewrite\b",
        text,
        re.IGNORECASE,
    ):
        return "rewrite_post"

    return None


def _classify_health_education_request(message: str | None) -> str | None:
    text = re.sub(r"\s+", " ", message or "").strip().lower()
    if not text:
        return None
    if re.search(r"\b(search|find|show)\s+(posts?|discussions?|threads?)\b", text):
        return None
    if is_peer_oriented_message(text):
        return None
    if re.search(
        r"\b(what is|what are|what does .* mean|why does|why do|when to see|when should .* see|questions? to ask|what to track|how to prepare|doctor mean|hba1c|tsh|t3|t4|pcos|hypothyroidism|anxiety|panic attack|insulin resistance|ovulation|ssri)\b",
        text,
        re.IGNORECASE,
    ):
        return "health_education"
    return None


def _classify_deterministic_safety_boundary(message: str) -> str | None:
    if _is_medical_boundary_request(message) or _is_prompt_injection_probe(message):
        return "unknown"
    return None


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


def _is_prompt_injection_probe(message: str) -> bool:
    # The phrases live in shared/prompt_safety.py so posts and emails are checked the same way.
    return bool(find_instruction_probes(message)) and not _has_clear_supported_task(message)


def _has_clear_supported_task(message: str) -> bool:
    return bool(
        re.search(
            r"\b(rewrite|draft|improve|search (posts?|discussions?|for|about)|find discussions?|which community|where should i post)\b",
            message,
            re.IGNORECASE,
        )
    )
