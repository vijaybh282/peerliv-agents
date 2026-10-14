from __future__ import annotations

import unittest

from starlette.exceptions import HTTPException

from shared.service_auth import check_service_token


class ServiceTokenTests(unittest.TestCase):
    def test_matching_token_is_accepted(self) -> None:
        check_service_token("secret", expected="secret", app_env="prod")

    def test_wrong_or_missing_token_is_rejected_when_configured(self) -> None:
        for provided in ("wrong", "", None):
            with self.subTest(provided=provided):
                with self.assertRaises(HTTPException) as ctx:
                    check_service_token(provided, expected="secret", app_env="dev")
                self.assertEqual(401, ctx.exception.status_code)

    def test_configured_token_is_enforced_even_in_dev(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            check_service_token(None, expected="secret", app_env="dev")
        self.assertEqual(401, ctx.exception.status_code)

    def test_unset_token_is_allowed_only_in_open_environments(self) -> None:
        for env in ("dev", "DEV", "local", "test", " dev "):
            with self.subTest(env=env):
                check_service_token(None, expected="", app_env=env)

    def test_unset_token_fails_closed_elsewhere(self) -> None:
        for env in ("prod", "production", "staging", "", None):
            with self.subTest(env=env):
                with self.assertRaises(HTTPException) as ctx:
                    check_service_token(None, expected="", app_env=env)
                self.assertEqual(503, ctx.exception.status_code)

    def test_destructive_operations_require_a_configured_token_even_in_dev(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            check_service_token(None, expected="", app_env="dev", require_configured=True)
        self.assertEqual(503, ctx.exception.status_code)

    def test_destructive_operations_work_with_a_valid_token(self) -> None:
        check_service_token("secret", expected="secret", app_env="dev", require_configured=True)


if __name__ == "__main__":
    unittest.main()
