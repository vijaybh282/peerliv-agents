import logging

from app.config import settings
from app.policies import get_category_policy
from app.schemas.state import AuthorContext, ModerationState, coerce_state
from app.services.langsmith_tracing import traceable
from shared.mcp_client import call_mcp_tool

logger = logging.getLogger(__name__)


COMMUNITY_NORMS: dict[str, str] = {
    "acne_skin": "Acne and skin health discussions often include acne routines, pigmentation, isotretinoin or retinoid experiences, steroid cream misuse risks, DIY remedies, affordability concerns, and appearance-related distress.",
    "pcos": "PCOS discussions often include irregular cycles, fertility concerns, insulin resistance, acne, weight changes, and treatment experiences such as metformin or lifestyle changes.",
    "diabetes": "Diabetes discussions often include blood sugar readings, insulin, metformin, HbA1c, diet adjustments, hypoglycemia concerns, and day-to-day management questions.",
    "thyroid": "Thyroid discussions often include TSH or T3/T4 results, hypothyroid or hyperthyroid symptoms, levothyroxine experiences, fatigue, weight shifts, and hair loss.",
    "mental-health": "Mental health discussions often include anxiety, depression, burnout, therapy, medication side effects, sleep disruption, emotional distress, and requests for support.",
    "general": "General peer support content includes symptoms, diagnosis journeys, treatment experiences, emotional support, healthcare system frustration, and practical coping tips.",
}


def _community_norms(community_name: str) -> str:
    policy = get_category_policy(community_name)
    if policy and policy.key in COMMUNITY_NORMS:
        return COMMUNITY_NORMS[policy.key]

    key = (community_name or "").strip().lower()
    for candidate, text in COMMUNITY_NORMS.items():
        if candidate in key:
            return text
    return COMMUNITY_NORMS["general"]


@traceable(name="moderation:assess_context", run_type="tool")
async def assess_context(state: ModerationState) -> dict:
    state = coerce_state(state)
    community_norms = _community_norms(state.community_name)

    if not state.author_user_id:
        return {
            "author_context": AuthorContext(),
            "community_norms": community_norms,
        }

    try:
        payload = await call_mcp_tool(
            server_url=settings.mcp_server_url,
            service_token=settings.mcp_service_token,
            tool_name="get_author_context",
            arguments={"user_id": int(state.author_user_id)},
            timeout=settings.request_timeout_seconds,
            verify_ssl=settings.mcp_verify_ssl,
        )

        return {
            "author_context": AuthorContext(
                post_count=int(payload.get("postCount", 0) or 0),
                warning_count=int(payload.get("warningCount", 0) or 0),
                account_age_days=int(payload.get("accountAgeDays", 0) or 0),
                is_verified=bool(payload.get("isVerified", False)),
                prior_violations=int(payload.get("priorViolations", 0) or 0),
                distress_post_count=int(payload.get("distressPostCount", 0) or 0),
                recent_post_titles=list(payload.get("recentPostTitles", []) or []),
            ),
            "community_norms": community_norms,
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("MCP author context fetch failed for user %s: %s", state.author_user_id, exc)
        return {
            "author_context": AuthorContext(),
            "community_norms": community_norms,
            "error": f"author_context_fallback:{type(exc).__name__}",
        }
