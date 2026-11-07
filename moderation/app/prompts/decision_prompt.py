from app.schemas.state import AuthorContext, ClassificationResult, ModerationState
from app.policies import build_category_policy_prompt
from shared.prompt_safety import UNTRUSTED_DATA_NOTE, fence


def _author_summary(author: AuthorContext | None) -> str:
    author = author or AuthorContext()
    return f"""
- post_count: {author.post_count}
- warning_count: {author.warning_count}
- account_age_days: {author.account_age_days}
- is_verified: {author.is_verified}
- prior_violations: {author.prior_violations}
- distress_post_count: {author.distress_post_count}
- recent_post_titles: {fence("author_recent_titles", "; ".join(author.recent_post_titles), 600)}
""".strip()


def _classification_summary(classification: ClassificationResult | None) -> str:
    classification = classification or ClassificationResult()
    return f"""
- is_safe: {classification.is_safe:.2f}
- is_misinformation: {classification.is_misinformation:.2f}
- is_crisis_signal: {classification.is_crisis_signal:.2f}
- is_spam: {classification.is_spam:.2f}
- is_promotional: {classification.is_promotional:.2f}
- is_harassment: {classification.is_harassment:.2f}
- is_sexual: {classification.is_sexual:.2f}
- is_violence: {classification.is_violence:.2f}
- is_medical_advice: {classification.is_medical_advice:.2f}
- is_community_content: {classification.is_community_content:.2f}
""".strip()


def build_decision_system_prompt() -> str:
    return """
You are the final moderation decision maker for PeerLiv, a peer health support community in India.
Decide whether the content should be approved, flagged, removed, escalated for crisis, or sent to manual review.

Required decision rules:
- First-time member with zero violations gets maximum benefit of the doubt.
- Crisis signal always escalates. Never remove crisis content.
- Health misinformation in a health community is serious and should be flagged at minimum.
- Short empathetic replies must never be penalized for being brief.
- When uncertain between flag and manual_review, choose manual_review.
- Prescriptive advice directed at other users is riskier than sharing personal experience.

Allowed decisions:
- approve
- flag
- remove
- crisis_escalate
- manual_review

Return only JSON:
{
  "decision": "approve|flag|remove|crisis_escalate|manual_review",
  "confidence": 0.0,
  "reason": "one paragraph for audit log",
  "author_message": "warm message to the author or null",
  "escalation_note": "note for human moderator or null",
  "dimensions_flagged": ["list", "of", "triggered", "dimensions"]
}
""".strip() + "\n\n" + UNTRUSTED_DATA_NOTE


def build_decision_user_prompt(state: ModerationState) -> str:
    title = (state.title or "").strip()
    return f"""
Community: {state.community_name}
Content type: {state.content_type}

Community norms:
{state.community_norms or "General peer support norms apply."}

Category-specific policy:
{build_category_policy_prompt(state.community_name)}

Classification scores:
{_classification_summary(state.classification)}

Author context:
{_author_summary(state.author_context)}

Title:
{fence("post_title", title, 300)}

Body:
{fence("post_body", state.body)}
""".strip()
