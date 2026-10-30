from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.routers.semantic_posts import router


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


INDEX_ENDPOINTS = (
    ("/v1/experimental/posts/index-all", {}),
    ("/v1/experimental/posts/trusted-knowledge/index", {"chunks": [], "recreateCollection": True}),
    ("/v1/experimental/posts/trusted-knowledge/index-all", {}),
)


class IndexEndpointAuthTests(unittest.TestCase):
    def test_index_endpoints_are_locked_when_no_token_is_configured_even_in_dev(self) -> None:
        with patch.object(settings, "service_token", ""), patch.object(settings, "app_env", "dev"):
            client = _client()
            for path, body in INDEX_ENDPOINTS:
                with self.subTest(path=path):
                    response = client.post(path, json=body)
                    self.assertEqual(503, response.status_code)

    def test_index_endpoints_reject_a_wrong_token(self) -> None:
        with patch.object(settings, "service_token", "secret"):
            client = _client()
            for path, body in INDEX_ENDPOINTS:
                with self.subTest(path=path):
                    response = client.post(path, json=body, headers={"x-service-token": "wrong"})
                    self.assertEqual(401, response.status_code)

    def test_search_endpoint_fails_closed_outside_dev_without_a_token(self) -> None:
        with patch.object(settings, "service_token", ""), patch.object(settings, "app_env", "prod"):
            response = _client().post(
                "/v1/experimental/posts/search-semantic", json={"query": "hair fall"}
            )
        self.assertEqual(503, response.status_code)


if __name__ == "__main__":
    unittest.main()
