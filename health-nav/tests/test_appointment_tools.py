import unittest
from unittest.mock import AsyncMock, patch

from app.config import settings
from app.tools import appointment_tools


class AppointmentContextCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_the_configured_certificate_check(self) -> None:
        for configured in (True, False):
            call = AsyncMock(return_value={"condition": "pcos"})
            with self.subTest(configured=configured), patch.object(
                appointment_tools, "call_mcp_tool", call
            ), patch.object(settings, "mcp_verify_ssl", configured):
                result = await appointment_tools.get_appointment_context(12)

                self.assertEqual({"condition": "pcos"}, result)
                self.assertIs(configured, call.await_args.kwargs["verify_ssl"])


if __name__ == "__main__":
    unittest.main()
