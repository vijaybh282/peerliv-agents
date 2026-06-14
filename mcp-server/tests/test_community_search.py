import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.tools.community import _search_semantic_posts


class CommunitySearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_semantic_endpoint_is_primary_and_sql_is_not_called_on_success(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "items": [{"postId": "1", "title": "Hair fall", "excerpt": "Hair loss", "communityName": "PCOS"}],
            "diagnostics": {"searchMode": "qdrant_semantic"},
        }
        client = Mock()
        client.post = AsyncMock(return_value=response)

        with patch("app.tools.community._http_client", return_value=client):
            result = await _search_semantic_posts("hair fall", "pcos", 5)

        self.assertEqual(1, client.post.call_count)
        self.assertIn("/v1/experimental/posts/search-semantic", client.post.call_args.args[0])
        self.assertEqual("qdrant_semantic", result["diagnostics"]["mcpSearchMode"])
        self.assertFalse(result["diagnostics"]["fallbackUsed"])

    async def test_sql_fallback_is_used_when_semantic_endpoint_times_out(self):
        sql_response = Mock()
        sql_response.raise_for_status.return_value = None
        sql_response.json.return_value = {
            "items": [{"postId": "2", "title": "Fallback", "excerpt": "SQL", "communityName": "PCOS"}],
        }
        client = Mock()
        client.post = AsyncMock(side_effect=[httpx.TimeoutException("slow"), sql_response])

        with patch("app.tools.community._http_client", return_value=client):
            result = await _search_semantic_posts("hair fall", "pcos", 5)

        self.assertEqual(2, client.post.call_count)
        self.assertIn("/v1/experimental/posts/search-semantic", client.post.call_args_list[0].args[0])
        self.assertIn("/api/internal/ai/posts/search", client.post.call_args_list[1].args[0])
        self.assertEqual("sql_fallback", result["diagnostics"]["mcpSearchMode"])
        self.assertTrue(result["diagnostics"]["fallbackUsed"])
        self.assertEqual("semantic_endpoint_timeout", result["diagnostics"]["fallbackReason"])


if __name__ == "__main__":
    unittest.main()
