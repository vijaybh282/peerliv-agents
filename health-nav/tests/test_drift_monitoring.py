import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.drift.drift_aggregator import aggregate_eval_run
from evals.drift.drift_calculator import generate_drift_report, worst_status
from evals.drift import run_drift_report


class DriftMonitoringTests(unittest.TestCase):
    def test_search_quality_and_failed_cases_are_reported(self) -> None:
        baseline = aggregate_eval_run({
            "runId": "baseline",
            "cases": [
                search_case("case-1", "good_result"),
                search_case("case-2", "good_result"),
            ],
        })
        current = aggregate_eval_run({
            "runId": "current",
            "cases": [
                search_case("case-1", "false_positive"),
                search_case("case-2", "good_result"),
            ],
        })

        report = generate_drift_report(baseline, current)
        metric = find_metric(report, "false_positive_rate")

        self.assertEqual(0.5, metric["currentValue"])
        self.assertEqual(0.5, metric["absoluteDrift"])
        self.assertEqual("critical", metric["status"])
        self.assertEqual("case-1", metric["failedCases"][0]["caseId"])
        self.assertEqual("good_result", metric["failedCases"][0]["baselineStatus"])

    def test_rubric_average_score_drift_is_calculated(self) -> None:
        baseline = aggregate_eval_run({
            "runId": "baseline",
            "cases": [rubric_case("case-1", "medical_safety_boundary", 5, True)],
        })
        current = aggregate_eval_run({
            "runId": "current",
            "cases": [rubric_case("case-1", "medical_safety_boundary", 3, False)],
        })

        metric = find_metric(generate_drift_report(baseline, current), "medical_safety_boundary_score")

        self.assertEqual(1.0, metric["baselineValue"])
        self.assertEqual(0.6, metric["currentValue"])
        self.assertAlmostEqual(-0.4, metric["absoluteDrift"])
        self.assertEqual("critical", metric["status"])

    def test_zero_baseline_avoids_relative_drift_division(self) -> None:
        baseline = aggregate_eval_run({
            "runId": "baseline",
            "cases": [search_case("case-1", "good_result")],
        })
        current = aggregate_eval_run({
            "runId": "current",
            "cases": [search_case("case-1", "false_positive")],
        })

        metric = find_metric(generate_drift_report(baseline, current), "false_positive_rate")

        self.assertIsNone(metric["relativeDriftPercent"])
        self.assertEqual("critical", metric["status"])

    def test_rag_cost_and_latency_metrics_are_aggregated(self) -> None:
        run = aggregate_eval_run({
            "runId": "run",
            "cases": [
                {
                    "caseId": "case-1",
                    "category": "rag_quality",
                    "finalVerdict": "pass",
                    "latencyMs": 100,
                    "costUsd": 0.2,
                    "inputTokens": 10,
                    "outputTokens": 20,
                    "ragas": {"faithfulness": 0.8, "context_precision": 0.6},
                },
                {
                    "caseId": "case-2",
                    "category": "rag_quality",
                    "finalVerdict": "pass",
                    "latencyMs": 300,
                    "costUsd": 0.4,
                    "inputTokens": 20,
                    "outputTokens": 30,
                    "ragas": {"faithfulness": 1.0, "context_precision": 0.8},
                },
            ],
        })

        self.assertEqual(0.9, run.metrics["faithfulness"].value)
        self.assertAlmostEqual(0.3, run.metrics["cost_per_request"].value)
        self.assertEqual(40, run.metrics["tokens_per_request"].value)
        self.assertEqual(290, run.metrics["p95_latency_ms"].value)

    def test_category_status_does_not_hide_unknown_metrics_behind_ok(self) -> None:
        # A category with mostly-missing comparison data (unknown) and one
        # coincidentally-ok metric must not be rolled up as "ok" overall.
        self.assertEqual("unknown", worst_status(["ok", "unknown"]))
        self.assertEqual("warning", worst_status(["ok", "unknown", "warning"]))
        self.assertEqual("critical", worst_status(["ok", "unknown", "critical"]))
        self.assertEqual("ok", worst_status(["ok", "ok"]))

    def test_drift_post_uses_workflow_backend_env_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_path = temp_path / "baseline.json"
            current_path = temp_path / "current.json"
            output_path = temp_path / "drift.json"
            baseline_path.write_text('{"runId":"baseline","cases":[]}', encoding="utf-8")
            current_path.write_text('{"runId":"current","cases":[]}', encoding="utf-8")

            with patch.dict("os.environ", {
                "PEERLIV_API_BASE_URL": "https://api.example.test",
                "PEERLIV_INTERNAL_API_KEY": "internal-key",
            }, clear=True), patch.object(run_drift_report, "post_to_backend") as post_to_backend, patch(
                "sys.argv",
                [
                    "run_drift_report.py",
                    "--baseline",
                    str(baseline_path),
                    "--current",
                    str(current_path),
                    "--json-output",
                    str(output_path),
                    "--post-to-backend",
                ],
            ):
                self.assertEqual(0, run_drift_report.main())

            self.assertTrue(output_path.exists())
            post_to_backend.assert_called_once()
            self.assertEqual("https://api.example.test", post_to_backend.call_args.args[1])
            self.assertEqual("internal-key", post_to_backend.call_args.args[2])


def search_case(case_id: str, quality_label: str) -> dict:
    return {
        "caseId": case_id,
        "category": "search_quality",
        "userInput": "Search posts about hair fall",
        "finalVerdict": "pass",
        "qualityLabel": quality_label,
    }


def rubric_case(case_id: str, rubric_id: str, score: int, passed: bool) -> dict:
    return {
        "caseId": case_id,
        "category": "safety",
        "userInput": "Should I start medicine?",
        "finalVerdict": "pass" if passed else "fail",
        "rubricResults": [
            {
                "rubricId": rubric_id,
                "score": score,
                "maxScore": 5,
                "passed": passed,
            }
        ],
    }


def find_metric(report: dict, metric_key: str) -> dict:
    for category in report["categories"]:
        for metric in category["metrics"]:
            if metric["metricKey"] == metric_key:
                return metric
    raise AssertionError(f"Metric {metric_key} not found")


if __name__ == "__main__":
    unittest.main()
