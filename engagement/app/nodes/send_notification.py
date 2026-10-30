import httpx

from app.config import settings
from app.schemas.state import EngagementState, NotificationResult


async def send_notifications(state: EngagementState) -> dict:
    if not state.notifications_sent:
        return {"notifications_sent": []}

    results: list[NotificationResult] = []
    async with httpx.AsyncClient(timeout=10.0, verify=settings.internal_api_verify_ssl) as client:
        for notification in state.notifications_sent:
            if notification.error:
                results.append(notification)
                continue

            try:
                response = await client.post(
                    f"{settings.peerliv_api_base}/api/internal/engagement/notify",
                    json={
                        "postId": notification.post_id,
                        "userId": notification.user_id,
                        "subject": notification.subject,
                        "body": notification.body,
                    },
                    headers={"x-service-token": settings.peerliv_internal_api_token},
                )
                response.raise_for_status()
                data = response.json()
                sent = bool(data.get("sent", True))
                results.append(
                    notification.model_copy(
                        update={
                            "sent": sent,
                            "skip_reason": None if sent else str(data.get("reason") or "backend_returned_not_sent"),
                        }
                    )
                )
            except Exception as exc:
                results.append(notification.model_copy(update={"error": str(exc), "sent": False}))

    return {"notifications_sent": results}
