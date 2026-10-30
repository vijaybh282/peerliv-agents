from __future__ import annotations

import asyncio
import statistics
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.metrics import registry
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services import sampling, trace_persistence
from app.services.sampling import ALL_REASONS, bucket_for, decide


def _state(trace_id: str = "t-1", **fields) -> AgentState:
    return AgentState(request=ChatRequest(userId="u1", message="hello"), trace_id=trace_id, **fields)


def _with_bucket(bucket: float):
    """Pin a trace's bucket, so a test does not depend on a particular id hashing a particular way."""
    return patch.object(sampling, "bucket_for", return_value=bucket)


class BucketTests(unittest.TestCase):
    def test_a_trace_always_gets_the_same_bucket(self) -> None:
        self.assertEqual(bucket_for("abc"), bucket_for("abc"))
        self.assertNotEqual(bucket_for("abc"), bucket_for("abd"))

    def test_buckets_are_in_range_and_spread_evenly(self) -> None:
        values = [bucket_for(f"trace-{i}") for i in range(20000)]

        self.assertTrue(all(0.0 <= v < 1.0 for v in values))
        self.assertAlmostEqual(0.5, statistics.mean(values), delta=0.01)
        for low in (0.0, 0.25, 0.5, 0.75):
            share = sum(low <= v < low + 0.25 for v in values) / len(values)
            self.assertAlmostEqual(0.25, share, delta=0.015)

    def test_the_real_sampling_rate_matches_the_configured_rate(self) -> None:
        with patch.object(settings, "live_sample_rate", 0.05), patch.object(settings, "live_sampling_enabled", True):
            sampled = sum(decide(_state(f"trace-{i}")).sampled for i in range(20000))

        self.assertAlmostEqual(0.05, sampled / 20000, delta=0.008)


class ReasonTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.multiple(settings, live_sampling_enabled=True, live_sample_rate=0.0, live_sample_problem_rate=0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ordinary_traffic_is_not_sampled_at_a_zero_rate(self) -> None:
        self.assertFalse(decide(_state()).sampled)

    def test_rare_risky_cases_are_always_sampled_even_at_a_zero_rate(self) -> None:
        cases = {
            "crisis": _state(crisis=True),
            "red_flag": _state(safety_metadata={"redFlagCategory": "chest_pain"}),
            "search_failed": _state(search_debug={"status": "failed"}),
            "translated": _state(original_message="मदद", source_script="DEVANAGARI"),
        }
        for reason, state in cases.items():
            with self.subTest(reason=reason):
                with _with_bucket(0.999):
                    decision = decide(state)
                self.assertTrue(decision.sampled)
                self.assertEqual((reason,), decision.reasons)

    def test_a_timed_out_search_counts_as_failed(self) -> None:
        self.assertIn("search_failed", decide(_state(search_debug={"status": "timeout"})).reasons)

    def test_frequent_problem_cases_follow_the_problem_rate(self) -> None:
        problem = _state(no_result=True, agent_name="FallbackHandler", search_debug={"searchMode": "sql_fallback"})
        with patch.object(settings, "live_sample_problem_rate", 0.25):
            with _with_bucket(0.10):
                inside = decide(problem)
            with _with_bucket(0.90):
                outside = decide(problem)

        self.assertEqual({"no_result", "fallback_reply", "keyword_fallback"}, set(inside.reasons))
        self.assertFalse(outside.sampled)

    def test_an_unknown_intent_counts_as_a_fallback_reply(self) -> None:
        with patch.object(settings, "live_sample_problem_rate", 1.0):
            self.assertIn("fallback_reply", decide(_state(intent="unknown")).reasons)

    def test_a_good_answer_is_sampled_only_by_the_random_slice(self) -> None:
        good = _state(intent="search_posts", agent_name="SearchHandler", search_debug={"status": "succeeded", "resultCount": 5})
        with patch.object(settings, "live_sample_rate", 0.05), patch.object(settings, "live_sample_problem_rate", 1.0):
            with _with_bucket(0.01):
                lucky = decide(good)
            with _with_bucket(0.5):
                unlucky = decide(good)

        self.assertEqual(("random",), lucky.reasons)
        self.assertFalse(unlucky.sampled)

    def test_several_reasons_are_all_reported(self) -> None:
        with patch.object(settings, "live_sample_rate", 1.0), _with_bucket(0.0):
            decision = decide(_state(crisis=True))

        self.assertEqual(("crisis", "random"), decision.reasons)

    def test_every_reason_used_is_in_the_bounded_list(self) -> None:
        with patch.multiple(settings, live_sample_rate=1.0, live_sample_problem_rate=1.0), _with_bucket(0.0):
            decision = decide(_state(
                crisis=True, no_result=True, intent="unknown", original_message="x",
                safety_metadata={"redFlagCategory": "chest_pain"}, search_debug={"status": "failed", "fallbackUsed": True},
            ))

        self.assertTrue(set(decision.reasons) <= set(ALL_REASONS))

    def test_rates_outside_zero_to_one_are_clamped(self) -> None:
        with patch.object(settings, "live_sample_rate", 7.0):
            self.assertTrue(decide(_state()).sampled)
        with patch.object(settings, "live_sample_rate", -3.0):
            self.assertFalse(decide(_state()).sampled)


class SwitchTests(unittest.TestCase):
    def test_switched_off_nothing_is_marked_not_even_a_crisis(self) -> None:
        with patch.object(settings, "live_sampling_enabled", False):
            decision = decide(_state(crisis=True))

        self.assertEqual((False, ()), (decision.sampled, decision.reasons))


class TraceIntegrationTests(unittest.TestCase):
    def test_the_trace_carries_the_decision_second_after_versions(self) -> None:
        with patch.object(settings, "live_sample_rate", 1.0):
            metadata = trace_persistence._build_trace_metadata(_state())

        self.assertEqual(["versions", "sampling"], list(metadata)[:2])
        self.assertTrue(metadata["sampling"]["sampled"])
        self.assertIn("bucket", metadata["sampling"])

    def test_the_decision_survives_json_and_is_findable_by_text(self) -> None:
        import json

        with patch.object(settings, "live_sample_rate", 1.0):
            text = json.dumps(trace_persistence._build_trace_metadata(_state()), separators=(",", ":"))

        self.assertIn('"sampled":true', text)
        self.assertIn('"reasons":["random"]', text)

    def test_persisting_counts_each_reason_once(self) -> None:
        class FakeClient:
            def __init__(self, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, json=None, headers=None): return MagicMock(raise_for_status=lambda: None)

        with (
            patch.object(settings, "live_sample_rate", 0.0),
            patch.object(trace_persistence, "refresh_dynamic", AsyncMock()),
            patch.object(trace_persistence.httpx, "AsyncClient", FakeClient),
            patch.object(trace_persistence, "record_sampling") as record,
        ):
            asyncio.run(trace_persistence.persist_agent_trace(
                ChatRequest(userId="u1", message="hello"), "t1", trace_persistence.utc_now(), 5, result=_state(crisis=True),
            ))

        record.assert_called_once_with(("crisis",))


class MetricTests(unittest.TestCase):
    def test_the_counter_is_labelled_by_reason(self) -> None:
        before = registry.ANSWERS_SAMPLED.labels(registry.AGENT, "crisis")._value.get()
        registry.record_sampling(("crisis", "random"))
        after = registry.ANSWERS_SAMPLED.labels(registry.AGENT, "crisis")._value.get()

        self.assertEqual(before + 1, after)

    def test_nothing_is_counted_for_an_unsampled_answer(self) -> None:
        registry.record_sampling(())
        registry.record_sampling(None)


if __name__ == "__main__":
    unittest.main()
