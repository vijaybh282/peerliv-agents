import unittest
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings
from app.main import app


class EngagementAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_token = settings.service_token
        settings.service_token = "test-service-token"
        self.client = TestClient(app)

    def tearDown(self) -> None:
        settings.service_token = self.previous_token

    def test_health_does_not_require_service_token(self) -> None:
        response = self.client.get("/v1/health")

        self.assertEqual(200, response.status_code)

    def test_trigger_run_rejects_missing_service_token(self) -> None:
        response = self.client.post("/v1/engagement/run")

        self.assertEqual(401, response.status_code)
        self.assertEqual({"detail": "Invalid service token"}, response.json())

    def test_trigger_run_rejects_invalid_service_token(self) -> None:
        response = self.client.post(
            "/v1/engagement/run",
            headers={"x-service-token": "wrong"},
        )

        self.assertEqual(401, response.status_code)

    def test_trigger_run_accepts_valid_service_token(self) -> None:
        with patch("app.main.run_once", new=AsyncMock(return_value={"ok": True})) as run_once:
            response = self.client.post(
                "/v1/engagement/run",
                headers={"x-service-token": "test-service-token"},
            )

        self.assertEqual(200, response.status_code)
        self.assertEqual({"ok": True}, response.json())
        run_once.assert_awaited_once_with(trigger_source="manual")

    def test_member_profile_upsert_rejects_missing_service_token(self) -> None:
        response = self.client.post(
            "/v1/member-profiles/upsert",
            json={"user_id": 1, "handle": "peer"},
        )

        self.assertEqual(401, response.status_code)

    def test_member_profile_upsert_accepts_valid_service_token(self) -> None:
        with patch(
            "shared.internal_api.member_profiles.upsert_member_profile",
            new=AsyncMock(return_value={"updated": True}),
        ) as upsert:
            response = self.client.post(
                "/v1/member-profiles/upsert",
                headers={"x-service-token": "test-service-token"},
                json={"user_id": 1, "handle": "peer"},
            )

        self.assertEqual(200, response.status_code)
        self.assertEqual({"updated": True}, response.json())
        upsert.assert_awaited_once_with(1, "peer")


if __name__ == "__main__":
    unittest.main()
