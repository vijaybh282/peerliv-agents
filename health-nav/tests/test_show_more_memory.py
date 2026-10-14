from __future__ import annotations

import unittest
from types import SimpleNamespace

from app.main import MAX_SHOWN_POST_IDS, _structured_context_for_response
from app.nodes.handlers import _previous_search_post_ids
from app.schemas.chat import ChatRequest, ConversationTurnContext


def _page(first: int, count: int = 5) -> list[dict]:
    return [
        {
            "postId": str(number),
            "title": f"Post {number}",
            "excerpt": f"Body {number}",
            "communityName": "PCOS",
        }
        for number in range(first, first + count)
    ]


def _request(previous: dict | None) -> ChatRequest:
    context = (
        ConversationTurnContext(
            conversationId="c1",
            structuredContext={"search": previous},
        )
        if previous
        else None
    )
    return ChatRequest(userId="u1", message="show more", recentContext=context)


def _turn(*, page: list[dict], previous: dict | None = None, action: str | None = None):
    return SimpleNamespace(
        intent="search_posts",
        follow_up_action=action,
        search_debug={"query": "pcos hair", "communityId": "pcos", "communityName": "PCOS", "resultCount": len(page), "results": page},
        request=_request(previous),
    )


def _search(context: dict) -> dict:
    return context["search"]


class ShownPostIdsTests(unittest.TestCase):
    def test_a_fresh_search_records_what_it_showed(self) -> None:
        context = _structured_context_for_response(_turn(page=_page(1)))

        self.assertEqual(["1", "2", "3", "4", "5"], _search(context)["shownPostIds"])

    def test_a_fresh_search_forgets_the_previous_search(self) -> None:
        previous = {"lastQuery": "old", "results": _page(90, 2), "shownPostIds": ["90", "91", "92"]}

        context = _structured_context_for_response(_turn(page=_page(1), previous=previous))

        self.assertEqual(["1", "2", "3", "4", "5"], _search(context)["shownPostIds"])

    def test_show_more_adds_to_what_was_shown_before(self) -> None:
        previous = {"lastQuery": "pcos hair", "results": _page(1), "shownPostIds": ["1", "2", "3", "4", "5"]}

        context = _structured_context_for_response(_turn(page=_page(6), previous=previous, action="search_more"))

        self.assertEqual([str(n) for n in range(1, 11)], _search(context)["shownPostIds"])

    def test_the_third_page_still_excludes_the_first(self) -> None:
        # Results keeps only 10, so after three pages page 1 is gone from it; shownPostIds is not.
        page_one_two = {
            "lastQuery": "pcos hair",
            "results": _page(1) + _page(6),
            "shownPostIds": [str(n) for n in range(1, 11)],
        }

        context = _structured_context_for_response(
            _turn(page=_page(11), previous=page_one_two, action="search_more")
        )

        search = _search(context)
        self.assertEqual(10, len(search["results"]))
        self.assertEqual([str(n) for n in range(1, 16)], search["shownPostIds"])

    def test_contexts_from_before_shown_post_ids_existed_still_work(self) -> None:
        previous = {"lastQuery": "pcos hair", "results": _page(1)}

        context = _structured_context_for_response(_turn(page=_page(6), previous=previous, action="search_more"))

        self.assertEqual([str(n) for n in range(1, 11)], _search(context)["shownPostIds"])

    def test_the_list_is_bounded_to_the_most_recent_ids(self) -> None:
        previous = {
            "lastQuery": "pcos hair",
            "results": _page(1),
            "shownPostIds": [str(n) for n in range(1, MAX_SHOWN_POST_IDS + 1)],
        }

        context = _structured_context_for_response(_turn(page=_page(1000), previous=previous, action="search_more"))

        ids = _search(context)["shownPostIds"]
        self.assertEqual(MAX_SHOWN_POST_IDS, len(ids))
        self.assertEqual("1004", ids[-1])
        self.assertNotIn("1", ids)

    def test_a_non_search_turn_carries_the_list_forward(self) -> None:
        previous = {"lastQuery": "pcos hair", "results": _page(1), "shownPostIds": ["1", "2", "3", "4", "5", "6"]}
        turn = SimpleNamespace(intent="general", follow_up_action=None, search_debug=None, request=_request(previous))

        context = _structured_context_for_response(turn)

        self.assertEqual(["1", "2", "3", "4", "5", "6"], _search(context)["shownPostIds"])


class PreviousPostIdsTests(unittest.TestCase):
    def _context(self, search: dict) -> ConversationTurnContext:
        return ConversationTurnContext(conversationId="c1", structuredContext={"search": search})

    def test_every_shown_id_is_excluded(self) -> None:
        context = self._context({"lastQuery": "q", "results": _page(11, 2), "shownPostIds": ["1", "2", "3", "11"]})

        self.assertEqual({"1", "2", "3", "11", "12"}, set(_previous_search_post_ids(context)))

    def test_without_the_new_field_the_results_are_used(self) -> None:
        context = self._context({"lastQuery": "q", "results": _page(1, 3)})

        self.assertEqual(["1", "2", "3"], _previous_search_post_ids(context))

    def test_nothing_is_excluded_without_a_search_context(self) -> None:
        self.assertEqual([], _previous_search_post_ids(None))


if __name__ == "__main__":
    unittest.main()
