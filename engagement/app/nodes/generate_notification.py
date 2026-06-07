import json
import re

from app.config import settings
from app.prompts.notification_prompt import NOTIFICATION_SYSTEM_PROMPT
from app.schemas.state import EngagementState, NotificationResult
from app.services.llm import get_llm
from shared.mcp_client import call_mcp_tool
from shared.cost.model_routing import route_for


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

        prompt = f"""Unanswered post:
Community: {post.community_name}
Title: {post.title}
Content: {post.body[:400]}
Posted by: @{post.author_handle}
Hours without reply: {post.hours_old:.0f}

Recipient:
Handle: @{candidate.handle}
Their recent posts: {', '.join(recent_titles) if recent_titles else 'no recent posts'}

Write a personalised email notification.
Return JSON only: {{"subject": "...", "body": "..."}}"""

        response = await llm.ainvoke(
            [
                {"role": "system", "content": NOTIFICATION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )

        try:
            data = json.loads(response.content.strip())
            results.append(
                NotificationResult(
                    post_id=post.post_id,
                    user_id=candidate.user_id,
                    handle=candidate.handle,
                    subject=str(data["subject"])[:500],
                    body=_strip_leading_greeting(str(data["body"]))[:2000],
                )
            )
        except Exception as exc:
            results.append(
                NotificationResult(
                    post_id=post.post_id,
                    user_id=candidate.user_id,
                    handle=candidate.handle,
                    subject="Someone in your community needs support",
                    body=f"A post in the {post.community_name} community has been waiting for a reply.",
                    error=str(exc),
                )
            )

    return {"notifications_sent": results}
