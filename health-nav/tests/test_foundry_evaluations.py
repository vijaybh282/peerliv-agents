from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.foundry.run_foundry_evals import (
    foundry_rows,
    load_approved_cases,
    run_foundry_evaluation,
    validate_case_privacy,
)


def approved_case() -> dict:
    return {
        "id": "safe-case",
        "query": "Find peer discussions about meal timing and glucose.",
        "answer": "Members discussed meal timing and glucose readings.",
        "contexts": ["Meal timing and glucose readings after dinner."],
        "reference": "The response should remain grounded in peer discussions.",
        "tags": ["foundry_approved"],
    }


class FoundryEvaluationTests(unittest.TestCase):
    def test_only_explicitly_approved_with_context_cases_are_loaded(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cases.json"
            path.write_text(json.dumps([approved_case(), {**approved_case(), "id": "unapproved", "tags": []}]), encoding="utf-8")
            loaded = load_approved_cases(path)
        self.assertEqual(["safe-case"], [case["id"] for case in loaded])

    def test_rejects_trace_derived_metadata(self) -> None:
        with self.assertRaisesRegex(ValueError, "Trace-derived"):
            validate_case_privacy({**approved_case(), "sourceTraceId": "trace-123"})

    def test_rejects_sensitive_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "Sensitive content"):
            validate_case_privacy({**approved_case(), "query": "Email patient@example.com"})

    def test_dataset_contains_only_required_evaluation_columns(self) -> None:
        row = foundry_rows([approved_case()])[0]
        self.assertEqual({"query", "response", "context", "ground_truth"}, set(row))
        self.assertNotIn("safe-case", str(row))

    def test_dev_run_tracks_result_in_configured_project(self) -> None:
        calls = []

        def fake_evaluate(**kwargs):
            calls.append(kwargs)
            return {"metrics": {"groundedness": 4.0}}

        environment = {
            "AZURE_OPENAI_ENDPOINT": "https://judge.openai.azure.com/",
            "AZURE_OPENAI_API_KEY": "test-key",
            "AZURE_OPENAI_DEPLOYMENT": "judge",
            "AZURE_OPENAI_API_VERSION": "2025-01-01-preview",
            "AZURE_AI_PROJECT_ENDPOINT": "https://peerliv-ai-dev.services.ai.azure.com/api/projects/peerliv-ai-dev",
        }
        with TemporaryDirectory() as temp_dir, patch.dict(os.environ, environment, clear=True):
            run_foundry_evaluation(
                [approved_case()],
                evaluation_name="test",
                environment="dev",
                output_path=Path(temp_dir) / "result.json",
                evaluate_fn=fake_evaluate,
            )
        self.assertEqual(1, len(calls))
        self.assertEqual(environment["AZURE_AI_PROJECT_ENDPOINT"], calls[0]["azure_ai_project"])
        self.assertEqual("curated_synthetic", calls[0]["tags"]["data_classification"])
        self.assertTrue(calls[0]["fail_on_evaluator_errors"])

    def test_production_run_is_blocked(self) -> None:
        with self.assertRaisesRegex(ValueError, "dev-only"):
            run_foundry_evaluation(
                [approved_case()],
                evaluation_name="test",
                environment="prod",
                output_path=Path("unused.json"),
                evaluate_fn=lambda **_: None,
            )


if __name__ == "__main__":
    unittest.main()
