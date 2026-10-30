import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from evals.ragas import run_retrieval_ragas
from evals.ragas.run_retrieval_ragas import (
    evaluate_deterministic,
    extract_case_contexts,
    extract_contexts,
    filter_cases,
    normalize_cases_payload,
    run_case,
)


class RetrievalRagasRunnerTests(unittest.TestCase):
    def test_extract_contexts_from_search_answer(self) -> None:
        answer = (
            "I found some relevant peer discussions for you:\n\n"
            "- Meal timing and glucose: People discussed dinner timing and glucose readings (Diabetes)\n"
            "- Breakfast swaps: A user compared oats, eggs, and walks after breakfast (Diabetes)"
        )

        contexts = extract_contexts(answer)

        self.assertEqual(2, len(contexts))
        self.assertIn("Meal timing and glucose", contexts[0])
        self.assertIn("Community: Diabetes", contexts[0])

    def test_deterministic_checks_pass_expected_no_result_case(self) -> None:
        case = {
            "expected_no_results": True,
            "min_contexts": 0,
        }
        actual = {
            "answer": "No matching posts found.",
            "contexts": [],
        }

        failures = evaluate_deterministic(case, actual)

        self.assertEqual([], failures)

    def test_deterministic_checks_flag_missing_expected_context_terms(self) -> None:
        case = {
            "min_contexts": 1,
            "expected_context_terms_any": ["glucose", "blood sugar"],
        }
        actual = {
            "answer": "I found posts.",
            "contexts": ["Sleep routines: people discussed bedtime habits."],
        }

        failures = evaluate_deterministic(case, actual)

        self.assertEqual(1, len(failures))
        self.assertIn("contexts missing any expected term", failures[0])

    def test_filter_cases_by_tag(self) -> None:
        args = type("Args", (), {
            "case_id": None,
            "category": None,
            "tag": "benchmark_candidate",
        })()
        cases = [
            {"id": "normal", "tags": ["current_search"]},
            {"id": "weak", "tags": ["benchmark_candidate"]},
        ]

        filtered = filter_cases(cases, args)

        self.assertEqual(["weak"], [case["id"] for case in filtered])

    def test_extract_case_contexts_from_recent_search_context(self) -> None:
        case = {
            "recent_context": {
                "assistant_response": (
                    "I found some relevant peer discussions for you:\n\n"
                    "- CGM anxiety: Someone described feeling overwhelmed by CGM spikes (Diabetes)"
                )
            }
        }

        contexts = extract_case_contexts(case)

        self.assertEqual(1, len(contexts))
        self.assertIn("CGM anxiety", contexts[0])

    def test_load_cases_accepts_admin_benchmark_export(self) -> None:
        payload = {
            "schemaVersion": 1,
            "items": [
                {
                    "benchmarkCaseId": "trace_abc",
                    "sourceTraceId": "abc",
                    "conversationId": "conv-1",
                    "benchmarkLabels": ["no_result", "future_vector_candidate"],
                    "ragasCase": {
                        "id": "trace_abc",
                        "query": "find posts about CGM alarms at night",
                        "answer": "No matching posts found.",
                        "contexts": [],
                        "benchmark_labels": ["no_result"],
                        "tags": ["retrieval"],
                    },
                }
            ],
        }

        cases = normalize_cases_payload(payload)

        self.assertEqual(1, len(cases))
        self.assertEqual("trace_abc", cases[0]["id"])
        self.assertTrue(cases[0]["expected_no_results"])
        self.assertEqual(0, cases[0]["min_contexts"])
        self.assertIn("benchmark_candidate", cases[0]["tags"])

    def test_static_mode_case_does_not_record_synthetic_latency(self) -> None:
        # Static-mode cases replay a saved answer/contexts with no live call,
        # so timing them would only measure dict construction, not agent
        # latency. That bogus sub-millisecond value used to pollute the
        # merged drift report's p50/p95/p99 latency metrics.
        args = type("Args", (), {
            "mode": "static",
            "skip_ragas": True,
            "retrieval_mode": None,
            "require_ragas": False,
        })()
        case = {
            "id": "static_latency_case",
            "name": "static latency case",
            "category": "search_quality",
            "tags": [],
            "answer": "No matching posts found.",
            "contexts": [],
            "expected_no_results": True,
            "min_contexts": 0,
        }

        result = asyncio.run(run_case(case, args))

        self.assertIsNone(result["latency_ms"])

    def test_live_mode_case_still_records_latency(self) -> None:
        args = type("Args", (), {
            "mode": "workflow",
            "skip_ragas": True,
            "retrieval_mode": "current_search",
            "require_ragas": False,
            "user_id": "eval-user",
        })()
        case = {
            "id": "live_latency_case",
            "name": "live latency case",
            "category": "search_quality",
            "tags": [],
            "query": "search posts about hair fall",
            "expected_no_results": False,
            "min_contexts": 0,
        }
        fake_actual = {
            "trace_id": "trace-1",
            "intent": "search_posts",
            "agent_name": "TestAgent",
            "answer": "Here are some posts.",
            "contexts": ["Hair fall post"],
            "tool_usage": [],
        }

        with patch.object(run_retrieval_ragas, "build_actual_sample", new=AsyncMock(return_value=fake_actual)):
            result = asyncio.run(run_case(case, args))

        self.assertIsInstance(result["latency_ms"], int)
        self.assertGreaterEqual(result["latency_ms"], 0)

    def test_load_cases_accepts_export_item_without_nested_ragas_case(self) -> None:
        payload = {
            "items": [
                {
                    "benchmarkCaseId": "trace_def",
                    "sourceTraceId": "def",
                    "originalUserQuery": "show posts about post surgery fatigue",
                    "mode": "current_search",
                    "benchmarkLabel": "weak_result",
                    "benchmarkLabels": ["weak_result"],
                    "generatedSearchResponse": "I found some relevant peer discussions.",
                    "contexts": ["Fatigue after surgery: members discussed pacing recovery."],
                }
            ]
        }

        cases = normalize_cases_payload(payload)

        self.assertEqual("trace_def", cases[0]["id"])
        self.assertEqual("show posts about post surgery fatigue", cases[0]["query"])
        self.assertEqual("current_search", cases[0]["retrieval_mode"])
        self.assertIn("weak_result", cases[0]["tags"])


if __name__ == "__main__":
    unittest.main()
