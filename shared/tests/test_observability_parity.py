from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.compare_observability_parity import compare_summaries, load_summary


def summary(requests: float, errors: float, latency: float, tokens: float = 0) -> dict[str, float]:
    return {
        "requestCount": requests,
        "errorCount": errors,
        "p95LatencyMs": latency,
        "totalTokens": tokens,
    }


class ObservabilityParityTests(unittest.TestCase):
    def test_matching_aggregate_summaries_pass(self) -> None:
        azure = {"peerliv-health-nav": summary(100, 2, 500, 10000)}
        langsmith = {"peerliv-health-nav": summary(96, 2, 540, 9500)}
        report = compare_summaries(azure, langsmith)
        self.assertEqual("passed", report["status"])

    def test_large_request_delta_fails(self) -> None:
        report = compare_summaries(
            {"peerliv-health-nav": summary(100, 1, 500)},
            {"peerliv-health-nav": summary(60, 1, 500)},
        )
        self.assertEqual("failed", report["status"])
        self.assertIn("request_count_delta", report["services"][0]["failures"])

    def test_missing_provider_service_fails(self) -> None:
        report = compare_summaries(
            {"peerliv-health-nav": summary(100, 1, 500)},
            {"peerliv-moderation": summary(100, 1, 500)},
        )
        self.assertEqual("failed", report["status"])
        self.assertTrue(all("service_missing_from_provider" in row["failures"] for row in report["services"]))

    def test_loader_rejects_trace_level_fields(self) -> None:
        payload = json.dumps(
            {
                "services": [
                    {
                        "service": "peerliv-health-nav",
                        "requestCount": 100,
                        "errorCount": 1,
                        "p95LatencyMs": 500,
                        "prompt": "private text",
                    }
                ]
            }
        )
        with patch.object(Path, "read_text", return_value=payload):
            with self.assertRaisesRegex(ValueError, "Unexpected parity fields"):
                load_summary(Path("summary.json"))


if __name__ == "__main__":
    unittest.main()
