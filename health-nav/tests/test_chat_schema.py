import unittest

from app.schemas.chat import ChatRequest


class ChatRequestSchemaTests(unittest.TestCase):
    def test_legacy_null_shown_post_ids_is_normalized_to_an_empty_list(self) -> None:
        request = ChatRequest.model_validate(
            {
                "userId": "u1",
                "message": "find posts about fatigue",
                "recentContext": {
                    "conversationId": "c1",
                    "structuredContext": {
                        "search": {
                            "lastQuery": "fatigue",
                            "resultCount": 0,
                            "results": [],
                            "shownPostIds": None,
                        }
                    },
                },
            }
        )

        search = request.recent_context.structured_context.search
        self.assertEqual([], search.shown_post_ids)


if __name__ == "__main__":
    unittest.main()
