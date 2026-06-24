import unittest

from fastapi.testclient import TestClient

from app.main import app
from app.metrics import registry
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState


class PrometheusMetricsTests(unittest.TestCase):
    def test_metrics_endpoint_returns_prometheus_text(self) -> None:
        response = TestClient(app).get("/metrics")

        self.assertEqual(200, response.status_code)
        self.assertIn("text/plain", response.headers["content-type"])
        self.assertIn("peerliv_agent_requests_total", response.text)

    def test_agent_result_records_request_latency_no_result_tokens_and_cost(self) -> None:
        result = AgentState(
            request=ChatRequest(userId="user-1", message="Search posts about HbA1c"),
            trace_id="trace-1",
            intent="search_posts",
            agent_name="SearchHandler",
            no_result=True,
            llm_calls=[
                {
                    "model": "gpt-4o-mini",
                    "promptTokens": 100,
                    "completionTokens": 25,
                    "totalCostUsd": 0.001,
                    "costPricingMissing": False,
                }
            ],
            tool_timing_details=[
                {
                    "toolName": "search_community_posts",
                    "durationMs": 50,
                    "status": "succeeded",
                    "searchMode": "qdrant_semantic",
                    "metadata": {
                        "searchMode": "qdrant_semantic",
                        "embeddingMs": 5,
                        "qdrantSearchMs": 10,
                        "embeddingCacheHit": False,
                        "cacheHit": True,
                    },
                }
            ],
        )

        registry.record_agent_success(result, 120)
        output = registry.metrics_response_body().decode("utf-8")

        self.assertIn('peerliv_agent_requests_total{agent="health-nav",status="ok"}', output)
        self.assertIn("peerliv_agent_request_duration_seconds", output)
        self.assertIn('peerliv_no_result_total{agent="health-nav"}', output)
        self.assertIn('peerliv_tool_duration_seconds', output)
        self.assertIn('tool="embedding"', output)
        self.assertIn('tool="qdrant_search"', output)
        self.assertIn('peerliv_search_cache_total{agent="health-nav",cache_type="embedding",result="miss"}', output)
        self.assertIn('peerliv_search_cache_total{agent="health-nav",cache_type="search_result",result="hit"}', output)
        self.assertIn('peerliv_llm_tokens_total{agent="health-nav",model="gpt-4o-mini",type="input"}', output)
        self.assertIn('peerliv_llm_cost_usd_total{agent="health-nav",model="gpt-4o-mini"}', output)

    def test_metric_definitions_do_not_use_unbounded_labels(self) -> None:
        banned = {"user_id", "post_id", "conversation_id", "trace_id", "query", "message", "error_message"}
        for metric in registry._FALLBACK_METRICS:
            labelnames = getattr(metric, "labelnames", getattr(metric, "_labelnames", ()))
            self.assertTrue(banned.isdisjoint(set(labelnames)))

    def test_semantic_response_cache_metrics_are_bounded(self) -> None:
        result = AgentState(
            request=ChatRequest(userId="user-1", message="What is HbA1c?"),
            trace_id="trace-1",
            intent="health_education",
            agent_name="TrustedEducationHandler",
            rag_diagnostics={
                "ragMode": "trusted_only",
                "semanticCache": {
                    "cacheType": "semantic_response",
                    "scope": "trusted_education",
                    "hit": True,
                },
                "cost": {"semanticCacheCostSavedUsd": 0.002},
                "latency": {"semanticCacheLatencySavedMs": 1250},
            },
        )

        registry.record_agent_success(result, 20)
        output = registry.metrics_response_body().decode("utf-8")

        self.assertIn(
            'peerliv_search_cache_total{agent="health-nav",cache_type="semantic_response_trusted_education",result="hit"}',
            output,
        )
        self.assertIn("peerliv_cache_cost_saved_usd_total", output)
        self.assertIn("peerliv_cache_latency_saved_seconds_total", output)
