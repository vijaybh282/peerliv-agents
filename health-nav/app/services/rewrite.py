import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.services.langsmith_tracing import safe_trace_fields, traceable
from app.services.llm import get_llm
from app.services.token_usage import llm_call_context
from app.config import settings
from shared.cost.model_routing import route_for

logger = logging.getLogger(__name__)


MAX_DRAFT_CHARS = 3500
MAX_TITLE_CHARS = 90
MAX_BODY_CHARS = 1400
MAX_SAFETY_NOTES = 3

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
LONG_ID_RE = re.compile(r"\b[A-Z0-9][A-Z0-9-]{7,}\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


REWRITE_PROMPT = """
You rewrite draft posts for PeerLiv, a peer health community.

Your task:
- Make the post clearer and easier for peers to respond to.
- Preserve the user's core concern and emotional tone.
- Generalize personal details that could identify the user.
- Avoid diagnosis, treatment instructions, medical certainty, or clinician-like advice.
- Use a supportive peer-community tone.
- Ask for peer experiences or practical support, not medical decisions.

Privacy and safety rules:
- Do not include phone numbers, emails, exact addresses, full names, IDs, links, or exact appointment/location details.
- Do not invent symptoms, diagnoses, medications, test results, timelines, or facts.
- Do not tell the user what condition they have or what treatment to start/stop/change.
- If medical care is relevant, phrase it generally, e.g. "I know I should discuss medical decisions with a clinician."
- Keep the post suitable for publishing in a peer support community.

Return strict JSON only. No markdown, no code fences, no commentary.
Use this exact shape:
{{
  "title": "clear post title, 8-90 characters",
  "body": "rewritten post body, 80-180 words when the draft has enough detail",
  "safetyNotes": [
    "short note about privacy or medical-safety improvement"
  ]
}}

Draft post:
\"\"\"{draft}\"\"\"

Community context, if any:
\"\"\"{community_id}\"\"\"
""".strip()


class RewriteResult(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS)
    body: str = Field(min_length=1, max_length=MAX_BODY_CHARS)
    safetyNotes: list[str] = Field(default_factory=list, max_length=MAX_SAFETY_NOTES)

    @field_validator("title", "body")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return WHITESPACE_RE.sub(" ", value).strip()

    @field_validator("safetyNotes")
    @classmethod
    def clean_notes(cls, value: list[str]) -> list[str]:
        cleaned = [WHITESPACE_RE.sub(" ", note).strip() for note in value if note.strip()]
        return cleaned[:MAX_SAFETY_NOTES]


@traceable(
    name="azure_openai:rewrite_post",
    run_type="chain",
    process_inputs=lambda inputs: safe_trace_fields(
        trace_id=inputs.get("trace_id"),
        user_id=inputs.get("user_id"),
        draft_length=len(inputs.get("draft") or ""),
        community_id=inputs.get("community_id"),
    ),
    process_outputs=lambda output: {
        "title_length": len(output.title),
        "body_length": len(output.body),
        "safety_note_count": len(output.safetyNotes or []),
    },
)
async def rewrite_post_for_peerliv(
    draft: str,
    community_id: str | None = None,
    trace_id: str | None = None,
    user_id: str | None = None,
) -> RewriteResult:
    safe_draft = _truncate(draft.strip(), MAX_DRAFT_CHARS)
    prompt = REWRITE_PROMPT.format(
        draft=safe_draft,
        community_id=community_id or "not specified",
    )

    started_at = time.perf_counter()
    try:
        route = route_for(
            "health-nav",
            "generate_dual_section",
            fallback_model=settings.azure_openai_deployment or "gpt-4o",
        )
        llm = get_llm(deployment=route.deployment)
        with llm_call_context(
            "rewrite",
            provider=route.provider,
            model=route.model,
            deployment=route.deployment or route.model,
            routing_tier=route.tier,
        ):
            result = await llm.ainvoke(prompt)
        parsed = _parse_rewrite_result(result.content)
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.info(
            "AI rewrite completed trace_id=%s user_id=%s community_id=%s draft_length=%s latency_ms=%s fallback=%s",
            trace_id,
            user_id,
            community_id,
            len(draft or ""),
            latency_ms,
            False,
        )
        return parsed
    except Exception:
        latency_ms = round((time.perf_counter() - started_at) * 1000)
        logger.exception(
            "AI rewrite failed; using fallback trace_id=%s user_id=%s community_id=%s draft_length=%s latency_ms=%s",
            trace_id,
            user_id,
            community_id,
            len(draft or ""),
            latency_ms,
        )
        return _fallback_rewrite(safe_draft)


def format_rewrite_response(result: RewriteResult) -> str:
    notes = result.safetyNotes or [
        "Review the draft before posting and remove any details that could identify you."
    ]
    safety_notes = "\n".join(f"- {note}" for note in notes[:MAX_SAFETY_NOTES])

    return (
        "Here is a PeerLiv-ready draft:\n\n"
        f"Title: {result.title}\n\n"
        "Body:\n"
        f"{result.body}\n\n"
        "Safety notes:\n"
        f"{safety_notes}"
    )


def _parse_rewrite_result(content: str) -> RewriteResult:
    payload = _extract_json(content)
    parsed: Any = json.loads(payload)
    return RewriteResult.model_validate(parsed)


def _extract_json(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = text.replace("```json", "", 1).replace("```", "", 1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in rewrite response.")

    return text[start : end + 1]


def _fallback_rewrite(draft: str) -> RewriteResult:
    sanitized = _redact_personal_details(draft)
    sanitized = WHITESPACE_RE.sub(" ", sanitized).strip()
    if not sanitized:
        sanitized = "I am looking for peer experiences and support around a health concern."

    opening = _ensure_sentence_end(sanitized)
    body = (
        f"{opening}\n\n"
        "I am hoping to hear from others who may have been through something similar. "
        "What helped you prepare for conversations with your clinician, manage day-to-day concerns, "
        "or feel less alone while figuring things out?"
    )

    return RewriteResult(
        title=_fallback_title(sanitized),
        body=_truncate(body, MAX_BODY_CHARS),
        safetyNotes=[
            "Personal contact details and long identifying numbers were generalized if present.",
            "The draft asks for peer experiences and avoids diagnosis or treatment instructions.",
        ],
    )


def _redact_personal_details(value: str) -> str:
    text = EMAIL_RE.sub("[email removed]", value)
    text = PHONE_RE.sub("[phone number removed]", text)
    text = URL_RE.sub("[link removed]", text)
    text = LONG_ID_RE.sub("[identifier removed]", text)
    return text


def _fallback_title(text: str) -> str:
    if "[email removed]" in text or "[phone number removed]" in text or "[identifier removed]" in text:
        return "Looking for peer experiences and support"

    words = re.findall(r"[\w'-]+", text)
    if len(words) >= 4:
        title = " ".join(words[:10]).strip()
        return _truncate(title[0].upper() + title[1:], MAX_TITLE_CHARS)

    return "Looking for peer experiences and support"


def _ensure_sentence_end(value: str) -> str:
    if value.endswith((".", "!", "?")):
        return value
    return f"{value}."


def _truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."
