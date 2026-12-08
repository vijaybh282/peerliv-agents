"""The contract of get_appointment_context, checked through a real MCP client.

The client talks to the server in memory; only the backend API and the caller's headers are faked.
"""

import json
import unittest
from unittest.mock import patch

import httpx
from fastmcp import Client
from fastmcp.exceptions import ToolError

from app import auth
from app.server import mcp
from app.tool_errors import ErrorCode
from app.tools import appointments

TOOL = "get_appointment_context"
TOKENS = {"health-token": "health-nav-agent", "moderation-token": "moderation-agent"}


def answers(status=200, **kwargs):
    return lambda request: httpx.Response(status, **kwargs)


def raises(error_type):
    def handler(request):
        raise error_type(f"secret detail about {request.url}", request=request)

    return handler


class AppointmentContextContractTests(unittest.IsolatedAsyncioTestCase):
    async def _call(self, arguments, backend=answers(json={}), token="health-token"):
        self.backend_requests = []

        def record(request):
            self.backend_requests.append(request)
            return backend(request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(record))
        headers = {"x-service-token": token} if token else {}
        with patch.object(auth, "_TOKEN_MAP", TOKENS), patch.object(
            appointments, "_http_client", lambda: client
        ), patch("app.auth.get_http_headers", lambda *args, **kwargs: headers):
            async with Client(mcp) as mcp_client:
                return await mcp_client.call_tool(TOOL, arguments)

    async def _error(self, arguments, **kwargs):
        with self.assertRaises(ToolError) as caught:
            await self._call(arguments, **kwargs)
        text = str(caught.exception)
        payload = json.loads(text)
        # The envelope: exactly these keys and types.
        self.assertEqual({"error"}, set(payload))
        error = payload["error"]
        self.assertEqual({"code", "message", "retryable"}, set(error))
        self.assertIn(error["code"], {code.value for code in ErrorCode})
        self.assertIsInstance(error["message"], str)
        self.assertIsInstance(error["retryable"], bool)
        # Nothing internal reaches the caller.
        for leaked in ("http", "/api/", "secret detail", "-token", "Traceback"):
            self.assertNotIn(leaked, text)
        return error

    async def test_input_schema_is_one_required_integer(self):
        async with Client(mcp) as mcp_client:
            tool = next(t for t in await mcp_client.list_tools() if t.name == TOOL)

        schema = tool.inputSchema
        self.assertEqual("object", schema["type"])
        self.assertEqual({"appointment_id"}, set(schema["properties"]), "ctx must not be published")
        self.assertEqual("integer", schema["properties"]["appointment_id"]["type"])
        self.assertEqual(["appointment_id"], schema["required"])

    async def test_every_code_is_listed_for_callers_and_none_is_renamed(self):
        async with Client(mcp) as mcp_client:
            tool = next(t for t in await mcp_client.list_tools() if t.name == TOOL)

        self.assertEqual(
            {
                "CALLER_NOT_ALLOWED",
                "INVALID_ARGUMENT",
                "NOT_FOUND",
                "CONSENT_REQUIRED",
                "UPSTREAM_AUTH_FAILED",
                "UPSTREAM_TIMEOUT",
                "UPSTREAM_UNAVAILABLE",
                "UPSTREAM_ERROR",
                "INTERNAL_ERROR",
            },
            {code.value for code in ErrorCode},
        )
        for code in ErrorCode:
            self.assertIn(code.value, tool.description)

    async def test_success_returns_the_backend_object_unchanged(self):
        body = {"appointmentId": 12, "condition": "pcos", "prepItems": [], "priorVisitRawNotes": None}

        result = await self._call({"appointment_id": 12}, backend=answers(json=body))

        self.assertEqual(body, result.structured_content)
        self.assertTrue(self.backend_requests[0].url.path.endswith("/api/internal/appointments/12/context"))

    async def test_each_backend_failure_has_its_own_code(self):
        cases = [
            ("missing appointment", answers(404), "NOT_FOUND", False),
            ("no consent", answers(403), "CONSENT_REQUIRED", False),
            ("bad service token", answers(401), "UPSTREAM_AUTH_FAILED", False),
            ("rate limited", answers(429), "UPSTREAM_UNAVAILABLE", True),
            ("server error", answers(500, text="secret detail"), "UPSTREAM_UNAVAILABLE", True),
            ("other client error", answers(400), "UPSTREAM_ERROR", False),
            ("not JSON", answers(text="<html>secret detail</html>"), "UPSTREAM_ERROR", False),
            ("not an object", answers(json=[1]), "UPSTREAM_ERROR", False),
            ("slow", raises(httpx.ReadTimeout), "UPSTREAM_TIMEOUT", True),
            ("unreachable", raises(httpx.ConnectError), "UPSTREAM_UNAVAILABLE", True),
        ]
        for label, backend, code, retryable in cases:
            with self.subTest(label):
                error = await self._error({"appointment_id": 5}, backend=backend)

                self.assertEqual((code, retryable), (error["code"], error["retryable"]))

    async def test_a_caller_that_is_not_allowed_never_reaches_the_backend(self):
        for token in ("moderation-token", "unknown", None):
            with self.subTest(token=token):
                error = await self._error({"appointment_id": 5}, token=token)

                self.assertEqual("CALLER_NOT_ALLOWED", error["code"])
                self.assertNotIn("health-nav", error["message"])
                self.assertEqual([], self.backend_requests)

    async def test_an_id_that_is_not_positive_never_reaches_the_backend(self):
        for appointment_id in (0, -1):
            with self.subTest(appointment_id=appointment_id):
                error = await self._error({"appointment_id": appointment_id})

                self.assertEqual("INVALID_ARGUMENT", error["code"])
                self.assertEqual([], self.backend_requests)

    async def test_a_wrong_type_is_rejected_by_the_framework_before_the_tool_runs(self):
        # Not in the JSON envelope: the MCP framework refuses it from the input schema.
        with self.assertRaises(ToolError):
            await self._call({"appointment_id": "twelve"})

        self.assertEqual([], self.backend_requests)


if __name__ == "__main__":
    unittest.main()
