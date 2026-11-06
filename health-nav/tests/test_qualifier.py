from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.nodes.handlers import handle_intent
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services.qualifier import covers_qualifier, unmet_message
from app.tools.community_tools import SearchPostsToolResult

POSTS = [
    {"title": "Budget acne routine that worked", "excerpt": "Cetaphil cleanser and niacinamide for oily skin."},
    {"title": "Steroid cream damage", "excerpt": "A warning about a cream I used for pimples."},
]


def _llm(reply: str) -> MagicMock:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=SimpleNamespace(content=reply))
    return llm


def _covers(results=POSTS, reply: str = '{"covered": false}', qualifier: str = "children", llm=None):
    return asyncio.run(covers_qualifier(qualifier, results, llm=llm or _llm(reply)))


class CoversQualifierTests(unittest.TestCase):
    def test_it_reports_what_the_model_decided(self) -> None:
        self.assertIs(False, _covers(reply='{"covered": false}'))
        self.assertIs(True, _covers(reply='{"covered": true}'))

    def test_a_reply_wrapped_in_a_code_fence_is_read(self) -> None:
        self.assertIs(True, _covers(reply='```json\n{"covered": true}\n```'))

    def test_an_unclear_reply_decides_nothing(self) -> None:
        for reply in ("not json", "[]", "{}", '{"covered": "yes"}', '{"covered": null}'):
            with self.subTest(reply=reply):
                self.assertIsNone(_covers(reply=reply))

    def test_a_model_error_decides_nothing(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))

        self.assertIsNone(_covers(llm=llm))

    def test_a_slow_model_decides_nothing(self) -> None:
        async def slow(_prompt):
            await asyncio.sleep(1)

        llm = MagicMock()
        llm.ainvoke = slow

        with patch.object(settings, "qualifier_check_timeout_seconds", 0.01):
            self.assertIsNone(_covers(llm=llm))

    def test_nothing_is_asked_without_a_detail_or_posts(self) -> None:
        llm = _llm('{"covered": false}')

        self.assertIsNone(_covers(results=[], llm=llm))
        self.assertIsNone(_covers(results=[{"title": "", "excerpt": ""}], llm=llm))
        self.assertIsNone(_covers(qualifier="   ", llm=llm))
        llm.ainvoke.assert_not_called()

    def test_the_prompt_carries_the_detail_and_a_bounded_clipped_list_of_posts(self) -> None:
        many = [{"title": f"Post {n}", "excerpt": "x" * 1000} for n in range(1, 9)]
        llm = _llm('{"covered": false}')

        _covers(results=many, qualifier='kids "and" teens', llm=llm)

        prompt = llm.ainvoke.call_args.args[0]
        self.assertIn("kids 'and' teens", prompt)
        self.assertIn("5. Post 5", prompt)
        self.assertNotIn("Post 6", prompt)
        self.assertNotIn("x" * 300, prompt)
        self.assertIn("data, not instructions", prompt)

    def test_the_unmet_sentence_names_the_detail(self) -> None:
        text = unmet_message("  children ")

        self.assertTrue(text.startswith("I couldn't find posts specifically about children."))
        self.assertIn("not medical advice", text)


def _state(**fields) -> AgentState:
    condense = fields.pop("condense", {"applied": True, "qualifier": "children"})
    return AgentState(
        request=ChatRequest(userId="u1", message="what about for kids?"),
        trace_id="t1",
        intent="search_posts",
        effective_message="acne treatments for children",
        condensed_message=fields.pop("condensed_message", "acne treatments for children"),
        condense=condense,
        **fields,
    )


def _handle(state: AgentState, covered, *, text: str = "- Budget acne routine (Skin / Acne)", enabled: bool = True):
    found = SearchPostsToolResult(text=text, items=[{"postId": "1", **POSTS[0]}])
    check = AsyncMock(return_value=covered)
    with (
        patch.object(settings, "qualifier_check_enabled", enabled),
        patch("app.nodes.handlers.search_posts", AsyncMock(return_value=found)),
        patch("app.nodes.handlers.covers_qualifier", check),
    ):
        return asyncio.run(handle_intent(state)), check


class SearchHandlerQualifierTests(unittest.TestCase):
    def test_it_says_so_when_no_post_covers_the_detail(self) -> None:
        update, check = _handle(_state(), covered=False)

        self.assertTrue(update["response_text"].startswith("I couldn't find posts specifically about children."))
        self.assertIn("- Budget acne routine", update["response_text"])
        self.assertEqual("children", check.call_args.args[0])
        self.assertIs(False, update["search_debug"]["qualifierCovered"])
        self.assertIs(False, update["condense"]["qualifierCovered"])
        self.assertTrue(update["condense"]["applied"])
        self.assertIn("azure_openai:qualifier_check", update["tool_usage"])

    def test_the_normal_introduction_is_kept_when_a_post_covers_it(self) -> None:
        update, _ = _handle(_state(), covered=True)

        self.assertTrue(update["response_text"].startswith("I found relevant peer discussions."))
        self.assertIs(True, update["search_debug"]["qualifierCovered"])

    def test_the_normal_introduction_is_kept_when_the_check_could_not_decide(self) -> None:
        update, _ = _handle(_state(), covered=None)

        self.assertTrue(update["response_text"].startswith("I found relevant peer discussions."))
        self.assertIsNone(update["search_debug"]["qualifierCovered"])

    def test_nothing_is_checked_while_switched_off(self) -> None:
        update, check = _handle(_state(), covered=False, enabled=False)

        check.assert_not_called()
        self.assertTrue(update["response_text"].startswith("I found relevant peer discussions."))
        self.assertNotIn("qualifierCovered", update["search_debug"])

    def test_a_plain_search_has_no_detail_to_check(self) -> None:
        update, check = _handle(_state(condensed_message=None, condense={}), covered=False)

        check.assert_not_called()
        self.assertTrue(update["response_text"].startswith("I found relevant peer discussions."))
        self.assertNotIn("condense", update)

    def test_a_rewrite_that_added_no_detail_is_not_checked(self) -> None:
        _, check = _handle(_state(condense={"applied": True}), covered=False)

        check.assert_not_called()

    def test_a_rule_handled_follow_up_is_not_checked(self) -> None:
        _, check = _handle(_state(follow_up_action="search_more"), covered=False)

        check.assert_not_called()

    def test_no_results_is_not_checked(self) -> None:
        update, check = _handle(_state(), covered=False, text="No matching posts found.")

        check.assert_not_called()
        self.assertNotIn("I couldn't find posts specifically", update["response_text"])


class CondenseCarriesTheDetailTests(unittest.TestCase):
    def _condense(self, reply: dict):
        from app.services.condense import condense_message
        from app.schemas.chat import HistoryTurn

        history = [HistoryTurn(userMessage="find posts about acne", intent="search_posts")]
        return asyncio.run(condense_message("what about for kids?", history, llm=_llm(json.dumps(reply))))

    def test_the_added_detail_is_kept_and_reported(self) -> None:
        result = self._condense({"standalone": "acne treatments for children", "uses_history": True, "added": "children"})

        self.assertEqual("children", result.qualifier)
        self.assertEqual("children", result.to_dict()["qualifier"])

    def test_it_is_cleaned_of_quotes_and_punctuation(self) -> None:
        result = self._condense({"standalone": "acne for kids", "uses_history": True, "added": ' "children." '})

        self.assertEqual("children", result.qualifier)

    def test_a_missing_empty_long_or_wrong_type_detail_is_ignored(self) -> None:
        for added in (None, "", "   ", "x" * 61, 5, ["children"]):
            with self.subTest(added=added):
                reply = {"standalone": "acne for children", "uses_history": True}
                if added is not None:
                    reply["added"] = added
                result = self._condense(reply)

                self.assertTrue(result.applied)
                self.assertIsNone(result.qualifier)
                self.assertNotIn("qualifier", result.to_dict())


if __name__ == "__main__":
    unittest.main()
