"""The MCP client sends a service token, so it must check the server's certificate by default."""

import unittest
from unittest.mock import patch

from shared.mcp_client import call_mcp_tool


class _Stop(Exception):
    pass


class McpClientCertificateTests(unittest.IsolatedAsyncioTestCase):
    async def _verify_passed_to_transport(self, **kwargs):
        seen = {}

        def transport(url, **transport_kwargs):
            seen.update(transport_kwargs)
            raise _Stop

        with patch("fastmcp.client.transports.SSETransport", transport):
            with self.assertRaises(_Stop):
                await call_mcp_tool(
                    server_url="https://mcp.example.test/mcp",
                    service_token="test-token",
                    tool_name="any_tool",
                    **kwargs,
                )
        return seen["verify"]

    async def test_certificate_is_checked_by_default(self):
        self.assertIs(True, await self._verify_passed_to_transport())

    async def test_a_caller_can_turn_the_check_off(self):
        self.assertIs(False, await self._verify_passed_to_transport(verify_ssl=False))


if __name__ == "__main__":
    unittest.main()
