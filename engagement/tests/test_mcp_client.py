import unittest

from shared.mcp_client import _coerce_tool_data


class ToolOutput:
    def __init__(self, result):
        self.result = result


class CallToolResult:
    def __init__(self, data=None, structured_content=None):
        self.data = data
        self.structured_content = structured_content


class McpClientTests(unittest.TestCase):
    def test_coerces_fastmcp_data_result_payload(self) -> None:
        payload = [{"postId": 95, "title": "Unanswered post"}]

        result = _coerce_tool_data(CallToolResult(data=ToolOutput(payload)))

        self.assertEqual(payload, result)

    def test_coerces_structured_result_payload(self) -> None:
        payload = [{"postId": 95, "title": "Unanswered post"}]

        result = _coerce_tool_data(
            CallToolResult(structured_content={"result": payload})
        )

        self.assertEqual(payload, result)


if __name__ == "__main__":
    unittest.main()
