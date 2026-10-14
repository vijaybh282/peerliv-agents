from __future__ import annotations

import unittest

from shared.evaluation_telemetry import drift_summary_attributes, evaluation_summary_attributes


class EvaluationTelemetryTests(unittest.TestCase):
    def test_evaluation_summary_excludes_content_and_identifiers(self) -> None:
        attributes = evaluation_summary_attributes(
            {
                "evaluationId": "user-controlled-id",
                "status": "completed",
                "summary": {"totalCases": 10, "passed": 8, "failed": 1, "warnings": 1},
                "cases": [{"query": "private", "answer": "private"}],
            }
        )
        self.assertEqual(10, attributes["peerliv.evaluation.total_cases"])
        self.assertEqual(1, attributes["peerliv.evaluation.failed"])
        self.assertNotIn("evaluationId", str(attributes))
        self.assertNotIn("private", str(attributes))

    def test_drift_summary_maps_critical_to_failed(self) -> None:
        attributes = drift_summary_attributes(
            {"overallStatus": "critical", "summary": {"totalMetrics": 12, "critical": 2, "warning": 1}}
        )
        self.assertEqual("failed", attributes["peerliv.evaluation.result"])
        self.assertEqual("critical", attributes["peerliv.evaluation.drift_status"])
        self.assertEqual(2, attributes["peerliv.evaluation.failed"])

    def test_ci_report_root_counts_are_normalized(self) -> None:
        attributes = evaluation_summary_attributes(
            {"passed": 8, "failed": 1, "skipped": 0, "results": [{}, {}]},
            "ci",
        )
        self.assertEqual("failed", attributes["peerliv.evaluation.result"])
        self.assertEqual(2, attributes["peerliv.evaluation.total_cases"])
        self.assertEqual(8, attributes["peerliv.evaluation.passed"])


if __name__ == "__main__":
    unittest.main()
