import unittest
from unittest.mock import patch

from app.nodes.handlers import NO_RESULTS_TEXT, handle_intent
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState


class SearchNoResultsResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_refined_community_search_does_not_present_empty_results_as_found(self) -> None:
        state = AgentState(
            request=ChatRequest(
                userId="user-123",
                message="search acne scars",
                communityId="acne-skin",
            ),
            trace_id="trace-123",
            intent="search_posts",
            follow_up_action="search_refine_community",
        )

        with patch("app.nodes.handlers.search_posts", return_value=NO_RESULTS_TEXT):
            result = await handle_intent(state)

        response = result["response_text"]
        self.assertIn("could not find close matching peer discussions in acne-skin", response)
        self.assertIn("try a broader search phrase", response)
        self.assertNotIn("found these peer discussions", response)
        self.assertNotIn(NO_RESULTS_TEXT, response)


if __name__ == "__main__":
    unittest.main()
