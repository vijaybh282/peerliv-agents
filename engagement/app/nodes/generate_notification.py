import json

import httpx

from app.config import settings
from app.prompts.notification_prompt import NOTIFICATION_SYSTEM_PROMPT
from app.schemas.state import EngagementState, NotificationResult
from app.services.llm import get_llm


async def _fetch_recent_titles(user_id: int) -> list[str]:
    url = f"{settings.peerliv_api_base}/api/internal/engagement/member/{user_id}/recent-posts"
    async with httpx.AsyncClient(timeout=5.0) as client:
        response = await client.get(
            url,
            params={"limit": 3},
            headers={"x-service-token": settings.peerliv_internal_api_token},
        )
        if response.status_code == 200:
            return [post["title"] for post in response.json()]
    return []


async def generate_notifications(state: EngagementState) -> dict:
    if not state.current_post or not state.filtered_candidates:
        return {"notifications_sent": state.notifications_sent}

    post = state.current_post
    llm = get_llm(temperature=0.4)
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
                    body=str(data["body"])[:2000],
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
