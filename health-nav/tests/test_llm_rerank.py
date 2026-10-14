from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.config import settings
from app.prototypes.semantic_posts.llm_rerank import build_prompt, llm_rerank, parse_order
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics


def _result(post_id: str, score: float = 0.5) -> SemanticPostResult:
    return SemanticPostResult(
        post_id=post_id,
        title=f"Title {post_id}",
        excerpt=f"<p>Body of post {post_id}</p>",
        community_id="pcos",
        community_name="PCOS",
        category_id=1,
        category_name="PCOS",
        tags=[],
        created_at="2026-06-01T00:00:00Z",
        status="published",
        visibility="public",
        score=score,
    )


def _llm(reply: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value = SimpleNamespace(content=reply)
    return llm


def _ids(results) -> list[str]:
    return [r.post_id for r in results]


class ParseOrderTests(unittest.TestCase):
    def test_a_plain_array_is_read_as_zero_based_indexes(self) -> None:
        self.assertEqual([2, 0, 1], parse_order("[3, 1, 2]", 3))

    def test_surrounding_text_and_code_fences_are_ignored(self) -> None:
        self.assertEqual([1, 0], parse_order("```json\n[2, 1]\n```", 2))

    def test_out_of_range_and_repeated_numbers_are_dropped(self) -> None:
        self.assertEqual([1, 0], parse_order("[2, 9, 2, 1, 0]", 2))

    def test_unusable_replies_return_none(self) -> None:
        for reply in ("", "no idea", "[]", '["a", "b"]', "[true, 1]", "[1, 2"):
            with self.subTest(reply=reply):
                self.assertIsNone(parse_order(reply, 3))


class LlmRerankTests(unittest.TestCase):
    def test_results_are_reordered_as_the_model_says(self) -> None:
        ranked = llm_rerank("q", [_result("a"), _result("b"), _result("c")], max_candidates=3, llm=_llm("[3, 1, 2]"))

        self.assertEqual(["c", "a", "b"], _ids(ranked))

    def test_candidates_the_model_leaves_out_are_kept_after_the_ranked_ones(self) -> None:
        ranked = llm_rerank("q", [_result("a"), _result("b"), _result("c")], max_candidates=3, llm=_llm("[3]"))

        self.assertEqual(["c", "a", "b"], _ids(ranked))

    def test_results_beyond_the_candidate_limit_are_not_sent_or_moved(self) -> None:
        llm = _llm("[2, 1]")
        results = [_result("a"), _result("b"), _result("c"), _result("d")]

        ranked = llm_rerank("q", results, max_candidates=2, llm=llm)

        self.assertEqual(["b", "a", "c", "d"], _ids(ranked))
        prompt = llm.invoke.call_args.args[0]
        self.assertIn("Title a", prompt)
        self.assertNotIn("Title c", prompt)

    def test_a_model_error_keeps_the_original_order(self) -> None:
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("rate limited")
        results = [_result("a"), _result("b")]

        self.assertEqual(["a", "b"], _ids(llm_rerank("q", results, max_candidates=2, llm=llm)))

    def test_an_unreadable_reply_keeps_the_original_order(self) -> None:
        results = [_result("a"), _result("b")]

        self.assertEqual(["a", "b"], _ids(llm_rerank("q", results, max_candidates=2, llm=_llm("I cannot decide"))))

    def test_nothing_is_sent_for_fewer_than_two_results(self) -> None:
        llm = _llm("[1]")

        self.assertEqual(["a"], _ids(llm_rerank("q", [_result("a")], max_candidates=5, llm=llm)))
        llm.invoke.assert_not_called()

    def test_the_prompt_has_the_question_and_plain_text_excerpts(self) -> None:
        prompt = build_prompt("hair fall", [_result("a")])

        self.assertIn("Question: hair fall", prompt)
        self.assertIn("1. Title a: Body of post a", prompt)
        self.assertNotIn("<p>", prompt)


class SearchIntegrationTests(unittest.TestCase):
    def _search(self, enabled: bool, llm: MagicMock):
        from app.prototypes.semantic_posts.cache import clear_semantic_search_caches

        clear_semantic_search_caches()
        results = [_result("a", 0.60), _result("b", 0.55), _result("c", 0.50)]
        with (
            patch.object(settings, "semantic_llm_rerank_enabled", enabled),
            patch.object(settings, "semantic_topic_rerank_weight", 0.0),
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1, 0.2]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=results),
            patch("app.services.llm.get_llm", return_value=llm),
        ):
            return semantic_search_posts_with_diagnostics(query="pcos help", top_k=3, community_id="pcos")

    def test_when_enabled_the_search_uses_the_model_order(self) -> None:
        response = self._search(True, _llm("[3, 2, 1]"))

        self.assertEqual(["c", "b", "a"], _ids(response.items))

    def test_when_disabled_the_model_is_not_called(self) -> None:
        llm = _llm("[3, 2, 1]")

        response = self._search(False, llm)

        self.assertEqual(["a", "b", "c"], _ids(response.items))
        llm.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
