from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from app.config import settings
from evals.retrieval.metrics import aggregate, evaluate_case, normalize_title
from shared.communities import KNOWN_COMMUNITY_SLUGS

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "retrieval" / "golden_set.json"


def _case(results, relevant, also=(), top_k=5, kind="paraphrase"):
    return evaluate_case(
        case_id="c", kind=kind, result_titles=results, relevant=relevant, also_relevant=also, top_k=top_k
    )


class NormalizeTitleTests(unittest.TestCase):
    def test_case_punctuation_html_and_spacing_are_ignored(self) -> None:
        self.assertEqual(
            normalize_title("  How OFTEN should thyroid levels be tested???? "),
            normalize_title("<p>How often should thyroid levels be tested</p>"),
        )
        self.assertEqual("", normalize_title(None))


class SingleRelevantDocumentTests(unittest.TestCase):
    def test_relevant_post_at_rank_one(self) -> None:
        outcome = _case(["A", "B", "C"], ["A"])

        self.assertEqual((1.0, 1.0, 1.0, 1.0), (outcome.hit, outcome.recall, outcome.mrr, outcome.ndcg))
        self.assertEqual(1, outcome.first_relevant_rank)

    def test_relevant_post_at_rank_three(self) -> None:
        outcome = _case(["X", "Y", "A", "Z"], ["A"])

        self.assertEqual(1.0, outcome.hit)
        self.assertAlmostEqual(1 / 3, outcome.mrr)
        # DCG = 2/log2(4) = 1.0, IDCG = 2/log2(2) = 2.0
        self.assertAlmostEqual(0.5, outcome.ndcg)

    def test_a_miss_scores_zero(self) -> None:
        outcome = _case(["X", "Y"], ["A"])

        self.assertEqual((0.0, 0.0, 0.0, 0.0), (outcome.hit, outcome.recall, outcome.mrr, outcome.ndcg))
        self.assertIsNone(outcome.first_relevant_rank)

    def test_a_relevant_post_below_top_k_does_not_count(self) -> None:
        self.assertEqual(0.0, _case(["X", "Y", "A"], ["A"], top_k=2).hit)


class MultipleDocumentTests(unittest.TestCase):
    def test_recall_counts_the_share_of_relevant_posts_found(self) -> None:
        outcome = _case(["A", "X", "B"], ["A", "B", "C", "D"])

        self.assertAlmostEqual(0.5, outcome.recall)

    def test_also_relevant_adds_gain_but_not_recall(self) -> None:
        outcome = _case(["A", "E"], ["A"], also=["E"])

        self.assertEqual(1.0, outcome.recall)
        # DCG = 2/1 + 1/log2(3); IDCG is the same ordering, so nDCG is 1.
        self.assertAlmostEqual(1.0, outcome.ndcg)

    def test_an_also_relevant_post_first_ranks_below_a_perfect_ordering(self) -> None:
        outcome = _case(["E", "A"], ["A"], also=["E"])

        expected = (1 / math.log2(2) + 2 / math.log2(3)) / (2 / math.log2(2) + 1 / math.log2(3))
        self.assertAlmostEqual(expected, outcome.ndcg)
        self.assertEqual(2, outcome.first_relevant_rank)


class DuplicateHandlingTests(unittest.TestCase):
    def test_a_repeat_of_the_same_post_adds_nothing_and_is_counted_as_a_duplicate(self) -> None:
        outcome = _case(["A", "A", "A", "B"], ["A", "B"])

        self.assertEqual(1.0, outcome.recall)  # both are found: A at rank 1, B at rank 4
        self.assertAlmostEqual(0.5, outcome.duplicate_rate)  # two of the four results are repeats
        # The repeats pushed B down to rank 4, which costs ranking quality.
        # DCG = 2/log2(2) + 2/log2(5); IDCG = 2/log2(2) + 2/log2(3).
        expected = (2 / math.log2(2) + 2 / math.log2(5)) / (2 / math.log2(2) + 2 / math.log2(3))
        self.assertAlmostEqual(expected, outcome.ndcg)
        self.assertLess(outcome.ndcg, 1.0)

    def test_repeats_in_the_top_slots_cost_ndcg_compared_with_distinct_results(self) -> None:
        with_repeats = _case(["A", "A", "A", "B"], ["A", "B"])
        distinct = _case(["A", "B", "X", "Y"], ["A", "B"])

        self.assertLess(with_repeats.ndcg, distinct.ndcg)
        self.assertEqual(1.0, distinct.ndcg)

    def test_title_variants_are_the_same_document(self) -> None:
        relevant = [["How often should thyroid levels be tested", "How often should thyroid levels be tested????"]]

        outcome = _case(["How often should thyroid levels be tested????", "x"], relevant)

        self.assertEqual(1.0, outcome.hit)

    def test_duplicates_of_a_non_relevant_post_still_count_as_wasted_slots(self) -> None:
        outcome = _case(["X", "X", "A"], ["A"])

        self.assertAlmostEqual(1 / 3, outcome.duplicate_rate)
        self.assertEqual(3, outcome.first_relevant_rank)


class NoAnswerTests(unittest.TestCase):
    def test_returning_nothing_is_the_correct_answer(self) -> None:
        outcome = _case([], [], kind="no_answer")

        self.assertFalse(outcome.answerable)
        self.assertTrue(outcome.abstained)

    def test_returning_results_is_a_failure(self) -> None:
        outcome = _case(["X", "Y"], [], kind="no_answer")

        self.assertFalse(outcome.abstained)
        self.assertEqual(2, outcome.returned)


class AggregateTests(unittest.TestCase):
    def test_summary_separates_answerable_and_no_answer_cases(self) -> None:
        outcomes = [
            _case(["A"], ["A"]),
            _case(["X", "A"], ["A"]),
            _case(["X"], ["A"]),
            _case([], [], kind="no_answer"),
            _case(["Y"], [], kind="no_answer"),
        ]

        summary = aggregate(outcomes)

        self.assertEqual((5, 3, 2), (summary["cases"], summary["answerableCases"], summary["noAnswerCases"]))
        self.assertAlmostEqual(2 / 3, summary["hitRate"], places=3)
        self.assertAlmostEqual((1 + 0.5 + 0) / 3, summary["mrr"], places=3)
        self.assertEqual(0.5, summary["correctAbstentionRate"])
        self.assertEqual(0.5, summary["avgResultsWhenNoAnswer"])
        self.assertEqual({"paraphrase", "no_answer"}, set(summary["byKind"]))

    def test_an_empty_run_does_not_divide_by_zero(self) -> None:
        summary = aggregate([])

        self.assertEqual(0, summary["cases"])
        self.assertEqual(0.0, summary["mrr"])


class GoldenSetIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        cls.cases = cls.golden["cases"]

    def test_it_says_the_labels_are_an_unreviewed_draft(self) -> None:
        self.assertIn("DRAFT", self.golden["meta"]["labelStatus"])

    def test_ids_are_unique_and_kinds_are_known(self) -> None:
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)))
        for case in self.cases:
            self.assertIn(case["kind"], {"paraphrase", "keyword", "scoped", "hard", "late_content", "multilingual", "reply_content", "no_answer"}, case["id"])
            self.assertTrue(case["query"].strip(), case["id"])

    def test_answerable_cases_have_labels_and_no_answer_cases_have_none(self) -> None:
        for case in self.cases:
            if case["kind"] == "no_answer":
                self.assertEqual([], case["relevant"], case["id"])
                self.assertEqual([], case.get("alsoRelevant", []), case["id"])
            else:
                self.assertTrue(case["relevant"], case["id"])

    def test_labelled_titles_normalise_to_something(self) -> None:
        for case in self.cases:
            for entry in [*case["relevant"], *case.get("alsoRelevant", [])]:
                for variant in [entry] if isinstance(entry, str) else entry:
                    self.assertTrue(normalize_title(variant), case["id"])

    def test_scoped_communities_exist(self) -> None:
        for case in self.cases:
            if "community" in case:
                self.assertIn(case["community"], KNOWN_COMMUNITY_SLUGS, case["id"])

    def test_the_set_covers_every_community_and_has_enough_negatives(self) -> None:
        kinds = [c["kind"] for c in self.cases]
        self.assertGreaterEqual(kinds.count("paraphrase"), 30)
        self.assertGreaterEqual(kinds.count("no_answer"), 5)
        prefixes = {c["id"].split("-")[0] for c in self.cases if c["kind"] == "paraphrase"}
        self.assertTrue({"dia", "mh", "pcos", "skin", "thy"} <= prefixes)


if __name__ == "__main__":
    unittest.main()
