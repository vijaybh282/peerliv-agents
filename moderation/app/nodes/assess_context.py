import logging

import httpx

from app.config import settings
from app.policies import get_category_policy
from app.schemas.state import AuthorContext, ModerationState, coerce_state
from app.services.langsmith_tracing import traceable

logger = logging.getLogger(__name__)


COMMUNITY_NORMS: dict[str, str] = {
    "acne_skin": "Acne and skin health discussions often include acne routines, pigmentation, isotretinoin or retinoid experiences, steroid cream misuse risks, DIY remedies, affordability concerns, and appearance-related distress.",
    "pcos": "PCOS discussions often include irregular cycles, fertility concerns, insulin resistance, acne, weight changes, and treatment experiences such as metformin or lifestyle changes.",
    "diabetes": "Diabetes discussions often include blood sugar readings, insulin, metformin, HbA1c, diet adjustments, hypoglycemia concerns, and day-to-day management questions.",
    "thyroid": "Thyroid discussions often include TSH or T3/T4 results, hypothyroid or hyperthyroid symptoms, levothyroxine experiences, fatigue, weight shifts, and hair loss.",
    "mental-health": "Mental health discussions often include anxiety, depression, burnout, therapy, medication side effects, sleep disruption, emotional distress, and requests for support.",
    "general": "General peer support content includes symptoms, diagnosis journeys, treatment experiences, emotional support, healthcare system frustration, and practical coping tips.",
}


def _internal_api_headers(trace_id: str | None = None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }
    # Internal Python -> .NET calls must use PEERLIV_INTERNAL_API_TOKEN.
    if settings.peerliv_internal_api_token:
        headers["x-service-token"] = settings.peerliv_internal_api_token
    if trace_id:
        headers["x-trace-id"] = trace_id
    return headers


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

    url = f"{settings.peerliv_api_base}/api/internal/moderation/author/{state.author_user_id}"
    try:
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds,
            verify=settings.verify_ssl,
        ) as client:
            response = await client.get(url, headers=_internal_api_headers(state.trace_id))
            response.raise_for_status()
            payload = response.json()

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
    except httpx.HTTPStatusError as exc:  # pragma: no cover
        if exc.response.status_code == 401:
            logger.warning(
                "Author context fetch unauthorized for user %s. Check PEERLIV_INTERNAL_API_TOKEN against API InternalAi:ServiceToken.",
                state.author_user_id,
            )
        else:
            logger.warning("Author context fetch failed for user %s: %s", state.author_user_id, exc)
        return {
            "author_context": AuthorContext(),
            "community_norms": community_norms,
            "error": f"author_context_fallback:{type(exc).__name__}",
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("Author context fetch failed for user %s: %s", state.author_user_id, exc)
        return {
            "author_context": AuthorContext(),
            "community_norms": community_norms,
            "error": f"author_context_fallback:{type(exc).__name__}",
        }
