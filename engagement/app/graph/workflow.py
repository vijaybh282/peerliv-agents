import uuid
from datetime import datetime, timezone

from langgraph.graph import END, StateGraph

from app.nodes.fetch_posts import fetch_unanswered_posts
from app.nodes.find_candidates import find_candidate_members
from app.nodes.filter_candidates import filter_candidates
from app.nodes.generate_notification import generate_notifications
from app.nodes.send_notification import send_notifications
from app.schemas.state import EngagementState


def _has_unanswered_posts(state) -> bool:
    if isinstance(state, dict):
        return bool(state.get("unanswered_posts"))
    return bool(state.unanswered_posts)


def build_engagement_graph():
    graph = StateGraph(EngagementState)

    graph.add_node("fetch_posts", fetch_unanswered_posts)
    graph.add_node("process_posts", _process_each_post)
    graph.add_node("send", send_notifications)

    graph.set_entry_point("fetch_posts")
    graph.add_conditional_edges(
        "fetch_posts",
        lambda state: "process_posts" if _has_unanswered_posts(state) else END,
    )
    graph.add_edge("process_posts", "send")
    graph.add_edge("send", END)

    return graph.compile()


async def _process_each_post(state: EngagementState) -> dict:
    all_notifications = []
    skipped = state.notifications_skipped
    skip_reasons = list(state.notification_skip_reasons)

    for post in state.unanswered_posts:
        post_state = state.model_copy(
            update={
                "current_post": post,
                "candidates": [],
                "filtered_candidates": [],
                "notifications_sent": [],
            }
        )

        post_state = EngagementState(
            **{
                **post_state.model_dump(),
                **await find_candidate_members(post_state),
            }
        )
        if not post_state.candidates:
            skipped += 1
            skip_reasons.append(f"post {post.post_id}: no candidate member profiles matched")
            continue

        post_state = EngagementState(
            **{
                **post_state.model_dump(),
                **await filter_candidates(post_state),
            }
        )
        if not post_state.filtered_candidates:
            skipped += 1
            skip_reasons.append(f"post {post.post_id}: all candidates are in notification cooldown")
            continue

        post_state = EngagementState(
            **{
                **post_state.model_dump(),
                **await generate_notifications(post_state),
            }
        )
        all_notifications.extend(post_state.notifications_sent)

    return {
        "notifications_sent": all_notifications,
        "notifications_skipped": skipped,
        "notification_skip_reasons": skip_reasons,
    }


engagement_graph = build_engagement_graph()


async def run_engagement_workflow() -> dict:
    state = EngagementState(
        run_id=uuid.uuid4().hex[:12],
        triggered_at=datetime.now(timezone.utc).isoformat(),
    )
    result = await engagement_graph.ainvoke(state)
    notifications = result.get("notifications_sent", [])

    def _value(notification, field: str):
        if isinstance(notification, dict):
            return notification.get(field)
        return getattr(notification, field)

    return {
        "run_id": result.get("run_id", state.run_id),
        "posts_processed": len(result.get("unanswered_posts", [])),
        "notifications_sent": len([n for n in notifications if _value(n, "sent")]),
        "notifications_failed": len([n for n in notifications if _value(n, "error")]),
        "notifications_skipped": result.get("notifications_skipped", 0)
        + len([n for n in notifications if _value(n, "skip_reason")]),
        "notification_skip_reasons": [
            *result.get("notification_skip_reasons", []),
            *[
                f"post {_value(n, 'post_id')} -> user {_value(n, 'user_id')}: {_value(n, 'skip_reason')}"
                for n in notifications
                if _value(n, "skip_reason")
            ],
        ],
    }
