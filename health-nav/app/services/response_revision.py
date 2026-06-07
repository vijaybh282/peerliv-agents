import logging
import re
import time

from app.services.langsmith_tracing import (
    safe_trace_fields,
    summarize_text_output,
    traceable,
)
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from app.config import settings
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 3000
MAX_INSTRUCTION_CHARS = 600
MAX_RESPONSE_CHARS = 1800


REVISION_PROMPT = """
You are helping revise a PeerLiv assistant response.

PeerLiv is a peer health community. Keep responses supportive, practical, privacy-preserving, and non-clinical.
Do not add diagnosis, treatment instructions, medical certainty, emergency triage, personal contact details, or facts not present in the previous response.

Follow-up instruction:
\"\"\"{instruction}\"\"\"

Previous assistant response:
\"\"\"{previous_response}\"\"\"

Return only the revised response. Preserve useful structure when it helps.
""".strip()


SIMPLIFY_PROMPT = """
You are simplifying a PeerLiv assistant response.

Keep the same meaning, avoid medical advice, and use plain language. Return only the simplified response.

Follow-up instruction:
\"\"\"{instruction}\"\"\"

Previous assistant response:
\"\"\"{previous_response}\"\"\"
""".strip()


@traceable(
    name="azure_openai:revise_response",
    run_type="chain",
    process_inputs=lambda inputs: safe_trace_fields(
        trace_id=inputs.get("trace_id"),
        user_id=inputs.get("user_id"),
        previous_response_length=len(inputs.get("previous_response") or ""),
        instruction_length=len(inputs.get("instruction") or ""),
        mode=inputs.get("mode"),
    ),
    process_outputs=summarize_text_output,
)
async def revise_previous_response(
    previous_response: str,
    instruction: str,
    *,
    mode: str,
    trace_id: str | None = None,
    user_id: str | None = None,
) -> str:
    safe_previous = _truncate(_clean(previous_response), MAX_CONTEXT_CHARS)
    safe_instruction = _truncate(_clean(instruction), MAX_INSTRUCTION_CHARS)
    if not safe_previous:
        return "I can revise the previous response, but I do not have enough previous context in this conversation."

    prompt_template = SIMPLIFY_PROMPT if mode == "simplify" else REVISION_PROMPT
    prompt = prompt_template.format(
        instruction=safe_instruction or "Make this clearer.",
        previous_response=safe_previous,
    )

    started_at = time.perf_counter()
    try:
        purpose = "summarization" if mode == "simplify" else "revision"
        route = route_for(
            "health-nav",
            "generate_dual_section",
            fallback_model=settings.azure_openai_deployment or "gpt-4o",
        )
        with llm_call_context(
            purpose,
            provider=route.provider,
            model=route.model,
            deployment=route.deployment or route.model,
            routing_tier=route.tier,
        ):
            result = await get_llm(deployment=route.deployment).ainvoke(prompt)
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.info(
            "AI response revision completed trace_id=%s user_id=%s mode=%s latency_ms=%s",
            trace_id,
            user_id,
            mode,
            latency_ms,
        )
        return _truncate(_strip_code_fence(result.content.strip()), MAX_RESPONSE_CHARS)
    except Exception:
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.exception(
            "AI response revision failed trace_id=%s user_id=%s mode=%s latency_ms=%s",
            trace_id,
            user_id,
            mode,
            latency_ms,
        )
        return _fallback_revision(safe_previous, safe_instruction, mode)


def _fallback_revision(previous_response: str, instruction: str, mode: str) -> str:
    if mode == "simplify":
        sentences = re.split(r"(?<=[.!?])\s+", previous_response)
        simple = " ".join(sentence for sentence in sentences[:3] if sentence)
        return simple or previous_response

    if "title" in instruction.lower():
        match = re.search(r"Title:\s*(.+)", previous_response, re.IGNORECASE)
        if match:
            return f"Title: {_truncate(match.group(1).strip(), 90)}"

    return previous_response


def _strip_code_fence(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = text.replace("```text", "", 1).replace("```", "", 1).strip()
    return text


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."
