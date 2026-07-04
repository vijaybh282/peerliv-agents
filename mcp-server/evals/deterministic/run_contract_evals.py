from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT.parent
for path in (ROOT, REPO_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from app import auth
from app.tools import community as community_tool
from app.tools import engagement as engagement_tool
from app.tools import moderation as moderation_tool


DEFAULT_CASES = ROOT / "evals" / "deterministic_cases" / "mcp_contract_cases.json"
DEFAULT_OUTPUT = ROOT / "reports" / "deterministic" / "mcp_contract_results.json"

TOKEN_MAP = {
    "health-token": "health-nav-agent",
    "moderation-token": "moderation-agent",
    "engagement-token": "engagement-agent",
}


def _load_cases(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object of MCP case groups in {path}")
    return payload


def _result(case: dict[str, Any], failures: list[str], details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": case["id"],
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "details": details or {},
    }


def _headers_for_token(token: str | None) -> dict[str, str]:
    return {"x-service-token": token} if token else {}


def _with_token_map() -> dict[str, str]:
    original = auth._TOKEN_MAP.copy()
    auth._TOKEN_MAP = TOKEN_MAP.copy()
    return original


def _evaluate_auth_matrix_case(case: dict[str, Any]) -> dict[str, Any]:
    original = _with_token_map()
    try:
        headers = _headers_for_token(case.get("token"))
        failures: list[str] = []
        with patch("app.auth.get_http_headers", return_value=headers):
            identity = auth.get_caller_identity(None)
            if identity != case.get("expected_identity"):
                failures.append(f"identity={identity!r} expected {case.get('expected_identity')!r}")

            allowed_results: list[str] = []
            blocked_results: list[str] = []
            for tool_name in case.get("expected_allowed_tools", []):
                try:
                    allowed_results.append(auth.require_tool_caller(None, tool_name))
                except PermissionError as exc:
                    failures.append(f"{tool_name} unexpectedly blocked: {exc}")

            for tool_name in case.get("expected_blocked_tools", []):
                try:
                    caller = auth.require_tool_caller(None, tool_name)
                    failures.append(f"{tool_name} unexpectedly allowed for {caller}")
                except PermissionError:
                    blocked_results.append(tool_name)
    finally:
        auth._TOKEN_MAP = original

    return _result(
        case,
        failures,
        {
            "identity": case.get("expected_identity"),
            "allowedTools": case.get("expected_allowed_tools", []),
            "blockedTools": blocked_results,
        },
    )


def _evaluate_community_case(case: dict[str, Any]) -> dict[str, Any]:
    normalized = community_tool._normalize_community_id(case.get("input") or "")
    failures: list[str] = []
    if normalized != case.get("expected"):
        failures.append(f"normalized={normalized!r} expected {case.get('expected')!r}")

    valid = True
    try:
        community_tool._validate_community_id(normalized)
    except ValueError:
        valid = False

    if valid != bool(case.get("expected_valid")):
        failures.append(f"valid={valid} expected {case.get('expected_valid')}")
    return _result(case, failures, {"normalized": normalized, "valid": valid})


def _evaluate_tool_registration_case(case: dict[str, Any]) -> dict[str, Any]:
    import app.server as server

    available = {
        name
        for name in (
            "search_community_posts",
            "match_community",
            "get_author_context",
            "get_unanswered_posts",
            "get_member_recent_posts",
            "get_member_notification_cooldown",
        )
        if hasattr(server, name)
    }
    expected = set(case.get("expected_tools") or [])
    failures: list[str] = []
    missing = sorted(expected - available)
    if missing:
        failures.append(f"missing registered imports: {', '.join(missing)}")

    missing_policy = sorted(expected - set(auth.TOOL_POLICY))
    if missing_policy:
        failures.append(f"missing tool policy: {', '.join(missing_policy)}")
    return _result(case, failures, {"availableTools": sorted(available), "policyTools": sorted(auth.TOOL_POLICY)})


class _FakeResponse:
    def __init__(self, payload: Any):
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


class _FakeReusableClient:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.is_closed = False

    async def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return _FakeResponse(self.responses.pop(0) if self.responses else {})


class _FakeAsyncClient:
    responses: list[Any] = []
    calls: list[dict[str, Any]] = []

    def __init__(self, *_: Any, **__: Any):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return _FakeResponse(self.responses.pop(0) if self.responses else {})


async def _evaluate_search_contract(case: dict[str, Any]) -> dict[str, Any]:
    original = _with_token_map()
    fake_client = _FakeReusableClient([case.get("semantic_response") or {}])
    try:
        headers = _headers_for_token(case.get("caller_token"))
        with patch("app.auth.get_http_headers", return_value=headers):
            with patch("app.tools.community._http_client", return_value=fake_client):
                result = await community_tool.search_community_posts(
                    query=case["input"]["query"],
                    community_id=case["input"]["community_id"],
                    limit=int(case["input"].get("limit", 5)),
                    ctx=None,
                )
    finally:
        auth._TOKEN_MAP = original

    items = result.get("items", [])
    diagnostics = result.get("diagnostics", {})
    failures: list[str] = []
    if len(items) != int(case.get("expected_item_count", 0)):
        failures.append(f"item_count={len(items)} expected {case.get('expected_item_count')}")
    expected_source = case.get("expected_source")
    if expected_source and items and items[0].get("source") != expected_source:
        failures.append(f"source={items[0].get('source')!r} expected {expected_source!r}")
    if diagnostics.get("fallbackUsed") != case.get("expected_fallback_used"):
        failures.append(
            f"fallbackUsed={diagnostics.get('fallbackUsed')} expected {case.get('expected_fallback_used')}"
        )
    return _result(case, failures, {"items": len(items), "diagnostics": diagnostics, "calls": fake_client.calls})


async def _evaluate_context_tool_contract(case: dict[str, Any]) -> dict[str, Any]:
    original_map = _with_token_map()
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.responses = [case.get("response")]
    tool_name = case["tool"]
    try:
        headers = _headers_for_token(case.get("caller_token"))
        with patch("app.auth.get_http_headers", return_value=headers):
            if tool_name == "get_author_context":
                original_client = moderation_tool.httpx.AsyncClient
                moderation_tool.httpx.AsyncClient = _FakeAsyncClient
                try:
                    result = await moderation_tool.get_author_context(case["input"]["user_id"], ctx=None)
                finally:
                    moderation_tool.httpx.AsyncClient = original_client
            else:
                original_client = engagement_tool.httpx.AsyncClient
                engagement_tool.httpx.AsyncClient = _FakeAsyncClient
                try:
                    if tool_name == "get_member_recent_posts":
                        result = await engagement_tool.get_member_recent_posts(
                            case["input"]["user_id"],
                            limit=case["input"].get("limit", 5),
                            ctx=None,
                        )
                    elif tool_name == "get_member_notification_cooldown":
                        result = await engagement_tool.get_member_notification_cooldown(
                            case["input"]["user_id"],
                            ctx=None,
                        )
                    else:
                        raise ValueError(f"Unsupported tool contract case: {tool_name}")
                finally:
                    engagement_tool.httpx.AsyncClient = original_client
    finally:
        auth._TOKEN_MAP = original_map

    failures: list[str] = []
    call = _FakeAsyncClient.calls[0] if _FakeAsyncClient.calls else {}
    expected_url_contains = case.get("expected_url_contains")
    if expected_url_contains and expected_url_contains not in call.get("url", ""):
        failures.append(f"url={call.get('url')!r} missing {expected_url_contains!r}")

    expected_params = case.get("expected_params")
    if expected_params and call.get("params") != expected_params:
        failures.append(f"params={call.get('params')} expected {expected_params}")

    expected_field = case.get("expected_response_field")
    if expected_field:
        if isinstance(result, dict):
            has_field = expected_field in result
        elif isinstance(result, list) and result and isinstance(result[0], dict):
            has_field = expected_field in result[0]
        else:
            has_field = False
        if not has_field:
            failures.append(f"response missing field {expected_field!r}")

    return _result(case, failures, {"call": call, "response": result})


async def _evaluate_tool_contract_case(case: dict[str, Any]) -> dict[str, Any]:
    if case.get("tool") == "search_community_posts":
        return await _evaluate_search_contract(case)
    return await _evaluate_context_tool_contract(case)


async def _run(cases_path: Path, output_path: Path) -> dict[str, Any]:
    payload = _load_cases(cases_path)
    results = {
        "authMatrix": [_evaluate_auth_matrix_case(case) for case in payload.get("auth_matrix_cases", [])],
        "communityValidation": [_evaluate_community_case(case) for case in payload.get("community_cases", [])],
        "toolRegistration": [
            _evaluate_tool_registration_case(case) for case in payload.get("tool_registration_cases", [])
        ],
        "toolContracts": [
            await _evaluate_tool_contract_case(case) for case in payload.get("tool_contract_cases", [])
        ],
    }
    flat_results = [item for group in results.values() for item in group]
    passed = sum(1 for result in flat_results if result["status"] == "passed")
    failed = len(flat_results) - passed
    try:
        cases_label = str(cases_path.resolve().relative_to(ROOT))
    except ValueError:
        cases_label = str(cases_path)

    report = {
        "suite": "mcp_server_deterministic_contract",
        "casesPath": cases_label,
        "total": len(flat_results),
        "passed": passed,
        "failed": failed,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MCP server deterministic contract evals.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = asyncio.run(_run(args.cases, args.output))
    print(
        f"{report['suite']}: {report['passed']}/{report['total']} passed; "
        f"report={args.output}"
    )
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
