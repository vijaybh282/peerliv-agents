from app.config import settings
from app.schemas.state import UnansweredPost
from shared.mcp_client import call_mcp_tool


async def fetch_unanswered_posts(state) -> dict:
    posts = await call_mcp_tool(
        server_url=settings.mcp_server_url,
        service_token=settings.mcp_service_token,
        tool_name="get_unanswered_posts",
        arguments={"hours_old": 0, "limit": 20, "newest_first": True},
        timeout=10.0,
        verify_ssl=settings.mcp_verify_ssl,
    )

    return {
        "unanswered_posts": [
            UnansweredPost(**post)
            for post in posts
        ]
    }
