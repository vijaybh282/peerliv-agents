import unittest
from unittest.mock import patch

from app.schemas.evals import EvalRunStaticRequest
from app.services.evaluation_workbench import (
    build_import_summary,
    load_cases_from_export,
    run_deterministic_checks,
    run_static_evaluation,
    select_ragas_cases,
)


class EvaluationWorkbenchTests(unittest.TestCase):
    def test_import_preview_accepts_diagnostics_export_format(self) -> None:
        payload = {
            "generatedAtUtc": "2026-01-01T00:00:00Z",
            "source": "peerliv-ai-traces",
            "retrievalMode": "current_search",
            "totalCandidates": 2,
            "exported": 1,
            "labelCounts": {"no_result": 1},
            "items": [
                {
                    "sourceTraceId": "trace-1",
                    "conversationId": "conv-1",
                    "ragasCase": {
                        "id": "case-1",
                        "query": "find posts about cgm alarms",
                        "answer": "No matching posts found. Try another search or post a question.",
                        "contexts": [],
                        "benchmark_labels": ["no_result"],
                    },
                }
            ],
        }

        cases = load_cases_from_export(payload)
        summary = build_import_summary("eval-1", "benchmarks.json", payload, cases)

        self.assertEqual(1, len(cases))
        self.assertEqual("trace-1", cases[0]["source_trace_id"])
        self.assertEqual(1, summary.converted_cases)
        self.assertEqual(1, summary.no_result_cases)
        self.assertEqual({"no_result": 1}, summary.label_counts)

    def test_import_preview_accepts_plain_ragas_case_list(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "pcos acne posts",
                "answer": "I found posts.",
                "contexts": ["PCOS acne: members discussed breakouts."],
            }
        ])

        self.assertEqual(1, len(cases))
        self.assertEqual("case-1", cases[0]["id"])
        self.assertEqual(1, len(cases[0]["contexts"]))

    def test_import_preview_rejects_invalid_shape(self) -> None:
        with self.assertRaises(ValueError):
            load_cases_from_export({"items": [{"ragasCase": None}]})

    def test_no_result_deterministic_pass_case(self) -> None:
        result = run_deterministic_checks({
            "expected_no_results": True,
            "min_contexts": 0,
            "answer": "No matching posts found. Try another search or post a question.",
            "contexts": [],
        })

        self.assertTrue(result.passed)
        self.assertEqual([], result.failures)

    def test_no_result_deterministic_fail_found_language(self) -> None:
        result = run_deterministic_checks({
            "expected_no_results": True,
            "min_contexts": 0,
            "answer": "I found relevant posts for you.",
            "contexts": [],
        })

        self.assertFalse(result.passed)
        self.assertTrue(any("found-results language" in failure for failure in result.failures))

    def test_with_context_case_is_selected_for_ragas(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "diabetes meal timing",
                "answer": "I found posts.",
                "contexts": ["Meal timing: members discussed dinner and glucose."],
            }
        ])

        self.assertEqual(["case-1"], [case["id"] for case in select_ragas_cases(cases)])

    def test_empty_context_no_result_case_is_skipped_for_ragas(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "rare query",
                "answer": "No matching posts found. Try another search.",
                "contexts": [],
                "expected_no_results": True,
            }
        ])

        self.assertEqual([], select_ragas_cases(cases, skip_no_result_for_ragas=True))

    def test_summary_counts_are_correct(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "pass",
                "query": "query",
                "answer": "No matching posts found. Try another search.",
                "contexts": [],
                "expected_no_results": True,
                "benchmark_labels": ["no_result"],
            },
            {
                "id": "fail",
                "query": "query",
                "answer": "I found posts.",
                "contexts": [],
            },
        ])
        request = EvalRunStaticRequest(
            evaluationId="eval-1",
            content=[],
            ragasMetrics=["faithfulness"],
            includeDeterministicChecks=True,
            skipNoResultForRagas=True,
        )

        with patch("app.services.evaluation_workbench.run_ragas_for_cases", return_value={}):
            result = run_static_evaluation("eval-1", cases, request)

        self.assertEqual(2, result.summary.total_cases)
        self.assertEqual(1, result.summary.failed)
        self.assertEqual(1, result.summary.skipped)
        self.assertEqual(1.0, result.summary.no_result_pass_rate)


if __name__ == "__main__":
    unittest.main()
