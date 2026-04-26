import types
import unittest

from app.services.token_usage import TokenUsageCallback


class TokenUsageTests(unittest.TestCase):
    def test_collects_token_usage_from_llm_output(self):
        callback = TokenUsageCallback()
        response = types.SimpleNamespace(
            llm_output={
                "token_usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 6,
                    "total_tokens": 16,
                }
            },
            generations=[],
        )

        callback.on_llm_end(response)

        self.assertEqual(10, callback.usage.prompt_tokens)
        self.assertEqual(6, callback.usage.completion_tokens)
        self.assertEqual(16, callback.usage.total_tokens)

    def test_collects_token_usage_from_ai_message_metadata(self):
        callback = TokenUsageCallback()
        message = types.SimpleNamespace(
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 8,
                "total_tokens": 20,
            }
        )
        generation = types.SimpleNamespace(message=message)
        response = types.SimpleNamespace(llm_output=None, generations=[[generation]])

        callback.on_llm_end(response)

        self.assertEqual(12, callback.usage.prompt_tokens)
        self.assertEqual(8, callback.usage.completion_tokens)
        self.assertEqual(20, callback.usage.total_tokens)


if __name__ == "__main__":
    unittest.main()
