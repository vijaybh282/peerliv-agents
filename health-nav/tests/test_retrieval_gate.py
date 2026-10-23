from __future__ import annotations

import json
import unittest
from pathlib import Path

from evals.retrieval.gate import evaluate, render

THRESHOLDS = json.loads((Path(__file__).resolve().parents[1] / "evals" / "retrieval" / "thresholds.json").read_text(encoding="utf-8"))


def _report(**overrides):
    summary = {
        "cases": 105, "hitRate": 0.988, "mrr": 0.937, "ndcg": 0.94, "duplicateRate": 0.0, "correctAbstentionRate": 1.0,
        "byKind": {
            "paraphrase": {"cases": 30, "hitRate": 1.0, "mrr": 1.0},
            "keyword": {"cases": 5, "hitRate": 1.0, "mrr": 1.0},
            "scoped": {"cases": 3, "hitRate": 1.0, "mrr": 1.0},
            "hard": {"cases": 14, "hitRate": 1.0, "mrr": 0.86},
            "late_content": {"cases": 10, "hitRate": 1.0, "mrr": 0.9},
            "multilingual": {"cases": 10, "hitRate": 1.0, "mrr": 0.875},
            "no_answer": {"cases": 10, "correctAbstentionRate": 1.0},
        },
    }
    summary.update({k: v for k, v in overrides.items() if k in summary})
    report = {"label": "nightly", "config": {"collection": "peerliv_peer_posts"}, "summary": summary, "missingLabelled": []}
    if "missingLabelled" in overrides:
        report["missingLabelled"] = overrides["missingLabelled"]
    return report


class GateTests(unittest.TestCase):
    def test_the_current_scores_pass(self) -> None:
        self.assertEqual([], evaluate(_report(), THRESHOLDS))

    def test_a_ranking_drop_fails_with_a_readable_message(self) -> None:
        failures = evaluate(_report(mrr=0.7), THRESHOLDS)

        self.assertEqual(1, len(failures))
        self.assertIn("overall: mrr 0.700 is below the minimum 0.880", failures[0])

    def test_a_drop_in_one_kind_fails_even_when_the_overall_score_holds(self) -> None:
        report = _report()
        report["summary"]["byKind"]["multilingual"]["hitRate"] = 0.4

        failures = evaluate(report, THRESHOLDS)

        self.assertEqual(["multilingual: hitRate 0.400 is below the minimum 0.800"], failures)

    def test_returning_results_for_questions_with_no_answer_fails(self) -> None:
        failures = evaluate(_report(correctAbstentionRate=0.5), THRESHOLDS)

        self.assertTrue(any("correctAbstentionRate" in f for f in failures))

    def test_duplicates_fail(self) -> None:
        failures = evaluate(_report(duplicateRate=0.11), THRESHOLDS)

        self.assertTrue(any("duplicateRate 0.110 is above the maximum 0.020" in f for f in failures))

    def test_a_kind_that_did_not_run_fails(self) -> None:
        report = _report()
        del report["summary"]["byKind"]["multilingual"]

        failures = evaluate(report, THRESHOLDS)

        self.assertEqual(["multilingual: no cases of this kind ran (was the golden set changed?)"], failures)

    def test_a_metric_missing_from_the_report_fails(self) -> None:
        report = _report()
        del report["summary"]["ndcg"]

        self.assertTrue(any("ndcg is missing" in f for f in evaluate(report, THRESHOLDS)))

    def test_labelled_posts_missing_from_the_index_fail_and_say_why(self) -> None:
        failures = evaluate(_report(missingLabelled=["para-1: Some title"]), THRESHOLDS)

        self.assertEqual(1, len(failures))
        self.assertIn("drifted", failures[0])
        self.assertIn("Some title", failures[0])

    def test_several_problems_are_all_reported(self) -> None:
        failures = evaluate(_report(mrr=0.5, hitRate=0.5), THRESHOLDS)

        self.assertGreaterEqual(len(failures), 2)

    def test_the_summary_says_passed_or_failed(self) -> None:
        self.assertIn("passed", render(_report(), []))
        text = render(_report(mrr=0.5), ["overall: mrr 0.500 is below the minimum 0.880"])
        self.assertIn("FAILED", text)
        self.assertIn("- overall: mrr", text)


class ThresholdFileTests(unittest.TestCase):
    def test_every_threshold_kind_exists_in_the_golden_set(self) -> None:
        golden = json.loads(
            (Path(__file__).resolve().parents[1] / "evals" / "retrieval" / "golden_set.json").read_text(encoding="utf-8-sig")
        )
        kinds = {case["kind"] for case in golden["cases"]}

        self.assertTrue(set(THRESHOLDS["byKind"]) <= kinds, set(THRESHOLDS["byKind"]) - kinds)

    def test_the_real_reports_checked_in_meet_the_thresholds(self) -> None:
        # The report the thresholds were set from must itself pass.
        report = json.loads(
            (Path(__file__).resolve().parents[1] / "reports" / "retrieval" / "multilingual-translated.json").read_text(encoding="utf-8")
        )
        report.setdefault("missingLabelled", [])

        self.assertEqual([], evaluate(report, THRESHOLDS))


if __name__ == "__main__":
    unittest.main()
