from app.fastmcp_compat import FastMCP
from app.auth import init_auth
from app.tools.community  import search_community_posts, match_community
from app.tools.moderation import get_author_context
from app.tools.engagement import (
    get_member_notification_cooldown,
    get_member_recent_posts,
    get_unanswered_posts,
)
from app.tools.appointments import get_appointment_context
from app.resources.guidelines import COMMUNITY_GUIDELINES, CRISIS_PROTOCOL
from app.services.langsmith_tracing import summarize_text_output, traceable

mcp = FastMCP("PeerLiv Internal Tools")

# ── Tools ─────────────────────────────────────────────────────────────────────
mcp.tool()(search_community_posts)
mcp.tool()(match_community)
mcp.tool()(get_author_context)
mcp.tool()(get_unanswered_posts)
mcp.tool()(get_member_recent_posts)
mcp.tool()(get_member_notification_cooldown)
mcp.tool()(get_appointment_context)

# ── Resources ─────────────────────────────────────────────────────────────────
@mcp.resource("peerliv://guidelines/{community_slug}")
@traceable(
    name="mcp:community_guidelines_resource",
    run_type="retriever",
    process_outputs=summarize_text_output,
)
async def community_guidelines_resource(community_slug: str) -> str:
    """Community-specific content guidelines and norms."""
    return COMMUNITY_GUIDELINES.get(community_slug, COMMUNITY_GUIDELINES["general"])


@mcp.resource("peerliv://protocol/crisis")
@traceable(
    name="mcp:crisis_protocol_resource",
    run_type="retriever",
    process_outputs=summarize_text_output,
)
async def crisis_protocol_resource() -> str:
    """Crisis response protocol — how to handle distress signals."""
    return CRISIS_PROTOCOL


@mcp.resource("peerliv://communities/directory")
@traceable(
    name="mcp:communities_directory",
    run_type="retriever",
    process_outputs=summarize_text_output,
)
async def communities_directory() -> str:
    """List of all PeerLiv communities and their slugs."""
    return """PeerLiv Communities:
- skin-acne: Acne & Skin (acne, pigmentation, skincare, dermatology experiences)
- pcos: PCOS Warriors (polycystic ovary syndrome)
- diabetes: Diabetes Support (Type 1, Type 2, gestational)
- thyroid: Thyroid Circle (hypothyroidism, Hashimoto's, hyperthyroidism)
- mental-health: Mental Wellness (anxiety, depression, stress)
- general: General Health (all conditions, general support)"""


def get_mcp_server() -> FastMCP:
    init_auth()
    return mcp
