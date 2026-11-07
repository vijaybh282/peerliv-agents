import json
import logging
import re

from app.config import settings
from app.prompts.notification_prompt import NOTIFICATION_SYSTEM_PROMPT
from app.schemas.state import EngagementState, NotificationResult
from app.services.copy_guard import unsafe_reason
from app.services.llm import get_llm
from shared.mcp_client import call_mcp_tool
from shared.cost.model_routing import route_for
from shared.prompt_safety import fence, sanitize_untrusted
from shared.prompt_shields import PromptShieldsClient

logger = logging.getLogger(__name__)

FALLBACK_SUBJECT = "Someone in your community needs support"


def _strip_leading_greeting(body: str) -> str:
    return re.sub(r"^\s*(hi|hello|hey)\s+@?[\w .'-]+,?\s*", "", body, flags=re.IGNORECASE)


async def _fetch_recent_titles(user_id: int) -> list[str]:
    posts = await call_mcp_tool(
        server_url=settings.mcp_server_url,
        service_token=settings.mcp_service_token,
        tool_name="get_member_recent_posts",
        arguments={"user_id": user_id, "limit": 3},
        timeout=5.0,
        verify_ssl=settings.mcp_verify_ssl,
    )
    return [post["title"] for post in posts]


def build_prompt(post, candidate, recent_titles: list[str]) -> str:
    """The user prompt. Everything a member wrote is fenced as data, never mixed in with the task."""
    return f"""Unanswered post:
Community: {post.community_name}
Title:
{fence("post_title", post.title, 300)}
Content:
{fence("post_content", post.body[:400], 400)}
Posted by: @{sanitize_untrusted(post.author_handle, 60)}
Hours without reply: {post.hours_old:.0f}

Recipient:
Handle: @{sanitize_untrusted(candidate.handle, 60)}
Their recent posts:
{fence("recipient_recent_posts", ", ".join(recent_titles) if recent_titles else "no recent posts", 600)}

Write a personalised email notification.
Return JSON only: {{"subject": "...", "body": "..."}}"""


def _shield_client() -> PromptShieldsClient:
    return PromptShieldsClient(
        settings.azure_content_safety_endpoint,
        settings.azure_content_safety_key,
        timeout=settings.prompt_shields_timeout_seconds,
    )


async def _flagged_by_prompt_shields(post, candidate, recent_titles: list[str]) -> bool:
    """Whether Prompt Shields says the post or the recipient's titles try to instruct the model.

    Only a positive answer stops the email: an unavailable or unconfigured service lets it go on as
    before, because the generated text is checked again before it can be sent.
    """
    if not settings.prompt_shields_enabled:
        return False
    client = _shield_client()
    if not client.configured:
        return False

    result = await client.analyze(None, [f"{post.title}\n{post.body[:400]}", ", ".join(recent_titles)])
    if not result.available:
        logger.warning("Prompt Shields unavailable for engagement error=%s", result.error)
    if result.attack_detected:
        logger.warning("Notification skipped: prompt injection suspected post_id=%s user_id=%s", post.post_id, candidate.user_id)
    return result.attack_detected


def _fallback(post, candidate, error: str) -> NotificationResult:
    return NotificationResult(
        post_id=post.post_id,
        user_id=candidate.user_id,
        handle=candidate.handle,
        subject=FALLBACK_SUBJECT,
        body=f"A post in the {post.community_name} community has been waiting for a reply.",
        error=error,
    )


def _result_from_reply(post, candidate, content: str) -> NotificationResult:
    """The notification from the model's reply, or the fixed template if the copy cannot be sent."""
    data = json.loads(content.strip())
    subject = str(data["subject"]).strip()[:500]
    body = _strip_leading_greeting(str(data["body"]))[:2000].strip()

    reason = unsafe_reason(subject, body)
    if reason:
        logger.warning(
            "Notification copy rejected post_id=%s user_id=%s reason=%s", post.post_id, candidate.user_id, reason
        )
        return _fallback(post, candidate, f"unsafe_copy:{reason}")

    return NotificationResult(
        post_id=post.post_id,
        user_id=candidate.user_id,
        handle=candidate.handle,
        subject=subject,
        body=body,
    )


async def generate_notifications(state: EngagementState) -> dict:
    if not state.current_post or not state.filtered_candidates:
        return {"notifications_sent": state.notifications_sent}

    post = state.current_post
    route = route_for(
        "engagement",
        "notification_copy",
        fallback_model=settings.azure_openai_deployment or "gpt-4o-mini",
    )
    llm = get_llm(temperature=0.4, deployment=route.deployment)
    results = list(state.notifications_sent)

    for candidate in state.filtered_candidates:
        recent_titles = await _fetch_recent_titles(candidate.user_id)

        if await _flagged_by_prompt_shields(post, candidate, recent_titles):
            results.append(_fallback(post, candidate, "prompt_injection"))
            continue

        response = await llm.ainvoke(
            [
                {"role": "system", "content": NOTIFICATION_SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(post, candidate, recent_titles)},
            ]
        )

        try:
            results.append(_result_from_reply(post, candidate, response.content))
        except Exception as exc:
            results.append(_fallback(post, candidate, str(exc)))

    return {"notifications_sent": results}
