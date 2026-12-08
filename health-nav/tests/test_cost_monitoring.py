from decimal import Decimal
from datetime import date
import asyncio
import io
import json
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import AsyncMock, patch

from shared.cost.calc import cost_for_usage
from shared.cost.langsmith_usage import extract_run_usage
from shared.cost.pricing import ModelDeployment, ModelRate, PricingConfig, normalize_model, normalize_provider
from shared.cost.resolution import cost_per_resolved
from shared.cost.rollup import build_rollup_payload, main, post_rollup
from shared.cost.schemas import TokenUsage


class CostMonitoringTests(unittest.TestCase):
    def test_cost_for_usage_uses_configured_rate(self) -> None:
        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-test",
                    deployment="gpt-test-dev",
                    input_per_1m_tokens=Decimal("2.50"),
                    output_per_1m_tokens=Decimal("10.00"),
                ),
            ),
        )

        cost = cost_for_usage(
            "azure_openai",
            "gpt-test",
            "gpt-test-dev",
            1000,
            500,
            pricing,
        )

        self.assertEqual(Decimal("0.0075"), cost.total_cost_usd)
        self.assertFalse(cost.pricing_missing)

    def test_cost_for_usage_normalizes_gpt_version_and_azure_provider(self) -> None:
        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                ),
            ),
        )

        cost = cost_for_usage(
            "azure",
            "gpt-4.1-mini-2025-04-14",
            None,
            1_000_000,
            1_000_000,
            pricing,
        )

        self.assertEqual("azure_openai", normalize_provider("azure"))
        self.assertEqual(
            "gpt-4.1-mini",
            normalize_model("gpt-4.1-mini-2025-04-14").normalized_model,
        )
        self.assertEqual(Decimal("2.0"), cost.total_cost_usd)
        self.assertFalse(cost.pricing_missing)

    def test_cost_for_usage_supports_model_aliases(self) -> None:
        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                    aliases=("chat-mini-prod",),
                ),
            ),
        )

        cost = cost_for_usage(
            "azure_openai",
            "chat-mini-prod",
            None,
            1_000_000,
            0,
            pricing,
        )

        self.assertEqual(Decimal("0.4"), cost.total_cost_usd)
        self.assertFalse(cost.pricing_missing)

    def test_missing_pricing_returns_zero_without_crashing(self) -> None:
        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        cost = cost_for_usage(
            TokenUsage(
                provider="azure_openai",
                model="unknown",
                deployment=None,
                input_tokens=1000,
                output_tokens=500,
            ),
            pricing,
        )

        self.assertEqual(Decimal("0"), cost.total_cost_usd)
        self.assertTrue(cost.pricing_missing)

    def test_extract_run_usage_reads_usage_metadata_variants(self) -> None:
        run = types.SimpleNamespace(
            id="run-1",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 8,
                "total_tokens": 20,
            },
            extra={
                "metadata": {
                    "ls_provider": "azure_openai",
                    "ls_model_name": "gpt-4o-mini",
                    "deployment": "mini-dev",
                }
            },
        )

        usage = extract_run_usage(run)

        self.assertEqual("run-1", usage.run_id)
        self.assertEqual("azure_openai", usage.provider)
        self.assertEqual("gpt-4o-mini", usage.model)
        self.assertEqual("mini-dev", usage.deployment)
        self.assertEqual(12, usage.input_tokens)
        self.assertEqual(8, usage.output_tokens)
        self.assertFalse(usage.missing_usage)

    def test_extract_run_usage_reads_invocation_params_and_outputs_usage_model(self) -> None:
        run = {
            "id": "run-variant",
            "extra": {
                "metadata": {"ls_provider": "azure"},
                "invocation_params": {
                    "azure_deployment": "peerliv-chat",
                    "model": "peerliv-chat",
                },
            },
            "outputs": {
                "usage_metadata": {
                    "input_tokens": 12,
                    "output_tokens": 8,
                    "model_name": "gpt-4.1-mini-2025-04-14",
                }
            },
        }

        usage = extract_run_usage(run)

        self.assertEqual("azure", usage.provider)
        self.assertEqual("gpt-4.1-mini-2025-04-14", usage.model)
        self.assertEqual("peerliv-chat", usage.deployment)
        self.assertEqual(20, usage.total_tokens)

    def test_extract_run_usage_reads_metadata_token_fields(self) -> None:
        run = {
            "id": "run-2",
            "metadata": {
                "provider": "azure_openai",
                "modelName": "gpt-4o-mini",
                "azureDeployment": "mini-dev",
                "promptTokens": "10",
                "completionTokens": "6",
            },
        }

        usage = extract_run_usage(run)

        self.assertEqual("gpt-4o-mini", usage.model)
        self.assertEqual("mini-dev", usage.deployment)
        self.assertEqual(10, usage.input_tokens)
        self.assertEqual(6, usage.output_tokens)
        self.assertEqual(16, usage.total_tokens)
        self.assertFalse(usage.missing_usage)

    def test_extract_run_usage_marks_missing_usage(self) -> None:
        usage = extract_run_usage({"id": "run-missing", "metadata": {"model": "gpt-test"}})

        self.assertTrue(usage.missing_usage)

    def test_build_rollup_payload_skips_empty_root_state_runs(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "root-state",
                        "run_type": "chain",
                        "outputs": {
                            "agent_name": "",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "llm_calls": [],
                            "response_text": "",
                        },
                    },
                ]

        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual([], payload["items"])

    def test_build_rollup_payload_reads_persisted_llm_calls(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "root-final",
                        "run_type": "chain",
                        "outputs": {
                            "traceMetadata": {
                                "llmCalls": [
                                    {
                                        "provider": "azure_openai",
                                        "model": "gpt-test",
                                        "deployment": "gpt-test-dev",
                                        "purpose": "rewrite",
                                        "promptTokens": 1000,
                                        "completionTokens": 500,
                                    }
                                ]
                            }
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-test",
                    deployment="gpt-test-dev",
                    input_per_1m_tokens=Decimal("1.00"),
                    output_per_1m_tokens=Decimal("2.00"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        item = payload["items"][0]
        self.assertEqual("gpt-test", item["model"])
        self.assertEqual("rewrite", item["purpose"])
        self.assertEqual(1000, item["inputTokens"])
        self.assertEqual(500, item["outputTokens"])
        self.assertEqual(0.002, item["costUsd"])

    def test_build_rollup_payload_excludes_tool_only_langsmith_runs(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "tool-run",
                        "run_type": "tool",
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 500},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                        },
                    },
                    {
                        "id": "llm-run",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 2000, "output_tokens": 250},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "purpose": "intent_classification",
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-test",
                    deployment=None,
                    input_per_1m_tokens=Decimal("1.00"),
                    output_per_1m_tokens=Decimal("2.00"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual(1, len(payload["items"]))
        item = payload["items"][0]
        self.assertEqual("intent_classification", item["purpose"])
        self.assertEqual(2000, item["inputTokens"])
        self.assertEqual(250, item["outputTokens"])

    def test_build_rollup_payload_groups_same_model_by_purpose(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "classify",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 100},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "purpose": "intent_classification",
                        },
                    },
                    {
                        "id": "rewrite",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 2000, "output_tokens": 500},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "purpose": "rewrite",
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-test",
                    deployment=None,
                    input_per_1m_tokens=Decimal("1.00"),
                    output_per_1m_tokens=Decimal("2.00"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        purposes = {item["purpose"]: item for item in payload["items"]}
        self.assertEqual({"intent_classification", "rewrite"}, set(purposes))
        self.assertEqual(1100, purposes["intent_classification"]["totalTokens"])
        self.assertEqual(2500, purposes["rewrite"]["totalTokens"])

    def test_build_rollup_payload_groups_by_day_agent_and_model(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                if project_name != "peerliv-chat-agent-dev":
                    return []
                return [
                    {
                        "id": "run-1",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 500},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "deployment": "gpt-test-dev",
                        },
                    },
                    {
                        "id": "run-2",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 2000, "output_tokens": 250},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "deployment": "gpt-test-dev",
                        },
                    },
                    {
                        "id": "run-missing",
                        "run_type": "llm",
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-test",
                            "deployment": "gpt-test-dev",
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-test",
                    deployment="gpt-test-dev",
                    input_per_1m_tokens=Decimal("1.00"),
                    output_per_1m_tokens=Decimal("2.00"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual("2026-06-05", payload["day"])
        self.assertEqual(1, len(payload["items"]))
        item = payload["items"][0]
        self.assertEqual("health-nav", item["agent"])
        self.assertEqual("gpt-test", item["model"])
        self.assertEqual(3, item["runCount"])
        self.assertEqual(3000, item["inputTokens"])
        self.assertEqual(750, item["outputTokens"])
        self.assertEqual(1, item["missingUsageCount"])
        self.assertEqual(0.0045, item["costUsd"])

    def test_build_rollup_payload_tracks_unknown_model_as_unpriced(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "run-unknown",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 10_000_000, "output_tokens": 9_700_000},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "unknown",
                        },
                    },
                ]

        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        item = payload["items"][0]
        self.assertEqual("unknown", item["model"])
        self.assertEqual(1, item["missingModelCount"])
        self.assertEqual(0, item["missingPricingCount"])
        self.assertEqual(19_700_000, item["unpricedTotalTokens"])
        self.assertEqual(1, item["unpricedRunCount"])
        self.assertTrue(item["pricingMissing"])
        self.assertEqual(1, payload["missingModelCount"])
        self.assertEqual(19_700_000, payload["unpricedTotalTokens"])
        self.assertEqual(1, payload["unpricedRunCount"])
        self.assertEqual(
            "19.7M tokens could not be priced because model/provider mapping is missing.",
            payload["pricingWarning"],
        )

    def test_build_rollup_payload_tracks_missing_pricing_for_known_model(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "run-unpriced",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 500},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-unconfigured",
                        },
                    },
                ]

        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        item = payload["items"][0]
        self.assertEqual(0, item["missingModelCount"])
        self.assertEqual(1, item["missingPricingCount"])
        self.assertEqual(1500, item["unpricedTotalTokens"])
        self.assertEqual(1, payload["missingPricingCount"])

    def test_build_rollup_payload_prices_gpt_41_mini_version_rows(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "run-priced",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
                        "metadata": {
                            "provider": "azure",
                            "model": "gpt-4.1-mini-2025-04-14",
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        item = payload["items"][0]
        self.assertEqual("azure_openai", item["provider"])
        self.assertEqual("azure", item["rawProvider"])
        self.assertEqual("gpt-4.1-mini", item["model"])
        self.assertEqual("gpt-4.1-mini-2025-04-14", item["rawModel"])
        self.assertEqual(2.0, item["costUsd"])
        self.assertFalse(item["pricingMissing"])
        self.assertIsNone(payload["pricingWarning"])

    def test_build_rollup_payload_maps_deployment_name_before_pricing(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "run-deployment",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1_000_000, "output_tokens": 0},
                        "metadata": {
                            "provider": "azure",
                            "model": "peerliv-chat",
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                    aliases=("peerliv-chat",),
                ),
            ),
            model_deployment_map={
                "peerliv-chat": ModelDeployment(provider="azure_openai", model="gpt-4.1-mini")
            },
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        item = payload["items"][0]
        self.assertEqual("azure_openai", item["provider"])
        self.assertEqual("gpt-4.1-mini", item["model"])
        self.assertEqual("peerliv-chat", item["rawModel"])
        self.assertEqual(0.4, item["costUsd"])
        self.assertFalse(item["pricingMissing"])

    def test_build_rollup_payload_collapses_raw_and_normalized_model_rows(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "run-versioned",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 500},
                        "metadata": {"provider": "azure", "model": "gpt-4.1-mini-2025-04-14"},
                    },
                    {
                        "id": "run-canonical",
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 2000, "output_tokens": 250},
                        "metadata": {"provider": "azure_openai", "model": "gpt-4.1-mini"},
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual(1, len(payload["items"]))
        item = payload["items"][0]
        self.assertEqual("azure_openai", item["provider"])
        self.assertEqual("gpt-4.1-mini", item["model"])
        self.assertEqual(2, item["runCount"])
        self.assertEqual(3000, item["inputTokens"])
        self.assertEqual(750, item["outputTokens"])

    def test_resolution_counts_use_root_request_traces_only(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": "root-resolved",
                        "run_type": "chain",
                        "metadata": {
                            "resolved": True,
                            "resolutionReason": "grounded_context",
                            "qualityLabel": "good",
                        },
                    },
                    {
                        "id": "child-llm",
                        "run_type": "llm",
                        "parent_run_id": "root-resolved",
                        "usage_metadata": {"input_tokens": 1_000_000, "output_tokens": 0},
                        "metadata": {
                            "provider": "azure_openai",
                            "model": "gpt-4.1-mini",
                            "resolved": False,
                        },
                    },
                ]

        pricing = PricingConfig(
            currency="USD",
            pricing_version="test",
            rates=(
                ModelRate(
                    provider="azure_openai",
                    model="gpt-4.1-mini",
                    deployment=None,
                    input_per_1m_tokens=Decimal("0.4"),
                    output_per_1m_tokens=Decimal("1.6"),
                ),
            ),
        )

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual(1, payload["resolutionItems"][0]["resolvedCount"])
        self.assertEqual(0, payload["resolutionItems"][0]["unresolvedCount"])
        self.assertEqual(0.4, payload["resolutionItems"][0]["totalCostUsd"])
        self.assertEqual(0.4, payload["resolutionItems"][0]["costPerResolvedUsd"])

    def test_resolution_requires_successful_root_reason(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {"id": "root-fallback", "metadata": {"resolved": True, "resolutionReason": "fallback_only"}},
                    {"id": "root-good", "metadata": {"resolved": True, "resolutionReason": "good_result"}},
                ]

        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={"peerliv-chat-agent-dev": "health-nav"},
            )

        self.assertEqual(1, payload["resolutionItems"][0]["resolvedCount"])
        self.assertEqual(1, payload["resolutionItems"][0]["unresolvedCount"])

    def test_build_rollup_payload_supports_agent_filter(self) -> None:
        class FakeClient:
            def list_runs(self, project_name, start_time=None, end_time=None):
                return [
                    {
                        "id": project_name,
                        "run_type": "llm",
                        "usage_metadata": {"input_tokens": 1, "output_tokens": 1},
                        "metadata": {"model": "gpt-test"},
                    }
                ]

        pricing = PricingConfig(currency="USD", pricing_version="test", rates=())

        with patch("shared.cost.rollup.load_pricing", return_value=pricing):
            payload = build_rollup_payload(
                date(2026, 6, 5),
                client=FakeClient(),
                project_to_agent={
                    "peerliv-chat-agent-dev": "health-nav",
                    "peerliv-moderation-dev": "moderation",
                },
                agent="moderation",
            )

        self.assertEqual(["moderation"], [item["agent"] for item in payload["items"]])

    def test_dry_run_prints_payload_and_does_not_post_backend(self) -> None:
        with patch("sys.argv", [
            "run_langsmith_cost_rollup.py",
            "--from",
            "2026-06-05",
            "--to",
            "2026-06-05",
            "--dry-run",
        ]), patch("shared.cost.rollup.build_rollup_payloads", return_value=[
            {"day": "2026-06-05", "source": "langsmith", "items": []}
        ]), patch("shared.cost.rollup.post_rollup", new_callable=AsyncMock) as post:
            output = io.StringIO()
            with redirect_stdout(output):
                main()

        self.assertEqual(0, post.await_count)
        self.assertEqual("2026-06-05", json.loads(output.getvalue())[0]["day"])

    def test_replace_flag_marks_payload_without_posting_in_dry_run(self) -> None:
        with patch("sys.argv", [
            "run_langsmith_cost_rollup.py",
            "--from",
            "2026-06-05",
            "--to",
            "2026-06-05",
            "--replace",
            "--dry-run",
        ]), patch("shared.cost.rollup.build_rollup_payloads", return_value=[
            {"day": "2026-06-05", "source": "langsmith", "items": []}
        ]):
            output = io.StringIO()
            with redirect_stdout(output):
                main()

        self.assertTrue(json.loads(output.getvalue())[0]["replace"])

    def test_post_rollup_skips_empty_payload(self) -> None:
        result = asyncio.run(
            post_rollup({
                "day": "2026-06-05",
                "source": "langsmith",
                "items": [],
            })
        )

        self.assertTrue(result["skipped"])
        self.assertEqual("no_items", result["reason"])

    def test_post_rollup_checks_the_certificate_unless_turned_off(self) -> None:
        payload = {"day": "2026-06-05", "source": "langsmith", "items": [{"agent": "health-nav"}]}
        cases = [(None, True), ("true", True), ("", True), ("false", False), (" False ", False)]
        for configured, expected in cases:
            env = {} if configured is None else {"PEERLIV_API_VERIFY_SSL": configured}
            with self.subTest(configured=configured), patch.dict("os.environ", env, clear=True), patch(
                "shared.cost.rollup.httpx.AsyncClient", side_effect=RuntimeError("stop before sending")
            ) as client:
                with self.assertRaisesRegex(RuntimeError, "stop before sending"):
                    asyncio.run(post_rollup(payload))

                self.assertIs(expected, client.call_args.kwargs["verify"])

    def test_cost_per_resolved_handles_zero_count(self) -> None:
        self.assertIsNone(cost_per_resolved(Decimal("1.23"), 0))


if __name__ == "__main__":
    unittest.main()
