from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT.parent
for path in (ROOT, REPO_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from app.graph import workflow as workflow_node
from app.nodes import filter_candidates as filter_node
from app.nodes import generate_notification as generate_node
from app.nodes import send_notification as send_node
from app.nodes.filter_candidates import filter_candidates
from app.nodes.generate_notification import generate_notifications
from app.nodes.send_notification import send_notifications
from app.schemas.state import CandidateMember, EngagementState, NotificationResult, UnansweredPost


DEFAULT_CASES = ROOT / "evals" / "deterministic_cases" / "engagement_contract_cases.json"
DEFAULT_OUTPUT = ROOT / "reports" / "deterministic" / "engagement_contract_results.json"


def _load_cases(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object of engagement case groups in {path}")
    return payload


def _state(**updates: Any) -> EngagementState:
    return EngagementState(
        run_id="eval-run",
        triggered_at="2026-07-04T00:00:00+00:00",
        **updates,
    )


def _candidate(payload: dict[str, Any]) -> CandidateMember:
    return CandidateMember(
        user_id=int(payload["user_id"]),
        handle=str(payload.get("handle") or "member"),
        relevance_score=float(payload.get("relevance_score", 0.9)),
        recent_post_titles=list(payload.get("recent_post_titles") or []),
    )


def _candidate_for_user(user_id: int) -> CandidateMember:
    return CandidateMember(
        user_id=user_id,
        handle=f"user{user_id}",
        relevance_score=0.9,
        recent_post_titles=[f"Recent post {user_id}"],
    )


def _post(payload: dict[str, Any]) -> UnansweredPost:
    return UnansweredPost(**payload)


def _notification(payload: dict[str, Any]) -> NotificationResult:
    return NotificationResult(**payload)


def _result(case: dict[str, Any], failures: list[str], details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": case["id"],
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "details": details or {},
    }


async def _evaluate_filter_case(case: dict[str, Any]) -> dict[str, Any]:
    calls: list[int] = []

    async def mock_call_mcp_tool(**kwargs: Any) -> dict[str, Any]:
        user_id = int(kwargs["arguments"]["user_id"])
        calls.append(user_id)
        return {"notifiedWithinDays": int((case.get("cooldowns") or {}).get(str(user_id), 0))}

    original = filter_node.call_mcp_tool
    filter_node.call_mcp_tool = mock_call_mcp_tool
    try:
        state = _state(candidates=[_candidate(item) for item in case.get("candidates", [])])
        result = await filter_candidates(state)
    finally:
        filter_node.call_mcp_tool = original

    actual_ids = [candidate.user_id for candidate in result.get("filtered_candidates", [])]
    expected_ids = [int(value) for value in case.get("expected_filtered_user_ids", [])]
    failures: list[str] = []
    if actual_ids != expected_ids:
        failures.append(f"filtered_user_ids={actual_ids} expected {expected_ids}")
    return _result(case, failures, {"filteredUserIds": actual_ids, "mcpCalls": calls})


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeLlm:
    def __init__(self, content: str):
        self.content = content
        self.calls: list[Any] = []

    async def ainvoke(self, messages: Any) -> _FakeMessage:
        self.calls.append(messages)
        return _FakeMessage(self.content)


async def _evaluate_notification_case(case: dict[str, Any]) -> dict[str, Any]:
    recent_titles = case.get("recent_titles") or {}
    llm_content = (
        str(case["llm_response_text"])
        if "llm_response_text" in case
        else json.dumps(case.get("llm_response") or {})
    )
    fake_llm = _FakeLlm(llm_content)

    async def mock_fetch_recent_titles(user_id: int) -> list[str]:
        return list(recent_titles.get(str(user_id), []))

    def mock_get_llm(*_: Any, **__: Any) -> _FakeLlm:
        return fake_llm

    original_fetch = generate_node._fetch_recent_titles
    original_get_llm = generate_node.get_llm
    generate_node._fetch_recent_titles = mock_fetch_recent_titles
    generate_node.get_llm = mock_get_llm
    try:
        state = _state(
            current_post=_post(case["post"]),
            filtered_candidates=[_candidate(item) for item in case.get("filtered_candidates", [])],
        )
        result = await generate_notifications(state)
    finally:
        generate_node._fetch_recent_titles = original_fetch
        generate_node.get_llm = original_get_llm

    notifications = result.get("notifications_sent", [])
    notification = notifications[0] if notifications else None
    failures: list[str] = []
    if not notification:
        return _result(case, ["expected one notification"])

    if notification.subject != case.get("expected_subject"):
        failures.append(f"subject={notification.subject!r} expected {case.get('expected_subject')!r}")
    for phrase in case.get("expected_body_excludes") or []:
        if phrase in notification.body:
            failures.append(f"body unexpectedly contains {phrase!r}")
    expected_error = bool(case.get("expected_error"))
    if bool(notification.error) != expected_error:
        failures.append(f"has_error={bool(notification.error)} expected {expected_error}")

    return _result(
        case,
        failures,
        {
            "subject": notification.subject,
            "hasError": bool(notification.error),
            "body": notification.body,
            "llmCalls": len(fake_llm.calls),
        },
    )


class _FakeResponse:
    def __init__(self, payload: dict[str, Any] | None = None, exc: Exception | None = None):
        self.payload = payload or {}
        self.exc = exc

    def raise_for_status(self) -> None:
        if self.exc:
            raise self.exc

    def json(self) -> dict[str, Any]:
        return self.payload


class _FakeAsyncClient:
    responses: list[_FakeResponse] = []
    calls: list[dict[str, Any]] = []

    def __init__(self, *_: Any, **__: Any):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if not self.responses:
            return _FakeResponse(exc=RuntimeError("missing fake response"))
        return self.responses.pop(0)


async def _evaluate_send_case(case: dict[str, Any]) -> dict[str, Any]:
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.responses = [
        _FakeResponse(payload=item) for item in case.get("backend_responses", [])
    ]
    original_client = send_node.httpx.AsyncClient
    send_node.httpx.AsyncClient = _FakeAsyncClient
    try:
        state = _state(notifications_sent=[_notification(item) for item in case.get("notifications", [])])
        result = await send_notifications(state)
    finally:
        send_node.httpx.AsyncClient = original_client

    notifications = result.get("notifications_sent", [])
    sent_count = sum(1 for item in notifications if item.sent)
    failed_count = sum(1 for item in notifications if item.error)
    skip_reasons = [item.skip_reason for item in notifications if item.skip_reason]

    failures: list[str] = []
    if sent_count != int(case.get("expected_sent", 0)):
        failures.append(f"sent={sent_count} expected {case.get('expected_sent')}")
    if failed_count != int(case.get("expected_failed", 0)):
        failures.append(f"failed={failed_count} expected {case.get('expected_failed')}")
    if skip_reasons != list(case.get("expected_skip_reasons", [])):
        failures.append(f"skip_reasons={skip_reasons} expected {case.get('expected_skip_reasons', [])}")

    return _result(
        case,
        failures,
        {
            "sent": sent_count,
            "failed": failed_count,
            "skipReasons": skip_reasons,
            "apiCalls": len(_FakeAsyncClient.calls),
        },
    )


async def _evaluate_process_case(case: dict[str, Any]) -> dict[str, Any]:
    async def mock_find_candidates(state: EngagementState) -> dict[str, Any]:
        post_id = str(state.current_post.post_id)
        return {
            "candidates": [
                _candidate_for_user(int(user_id))
                for user_id in (case.get("candidate_user_ids_by_post") or {}).get(post_id, [])
            ]
        }

    async def mock_filter_candidates(state: EngagementState) -> dict[str, Any]:
        post_id = str(state.current_post.post_id)
        return {
            "filtered_candidates": [
                _candidate_for_user(int(user_id))
                for user_id in (case.get("filtered_user_ids_by_post") or {}).get(post_id, [])
            ]
        }

    async def mock_generate_notifications(state: EngagementState) -> dict[str, Any]:
        post_id = str(state.current_post.post_id)
        return {
            "notifications_sent": [
                NotificationResult(
                    post_id=state.current_post.post_id,
                    user_id=int(user_id),
                    handle=f"user{user_id}",
                    subject="A PeerLiv question needs support",
                    body="A member asked a question that matches your experience.",
                )
                for user_id in (case.get("generated_user_ids_by_post") or {}).get(post_id, [])
            ]
        }

    original_find = workflow_node.find_candidate_members
    original_filter = workflow_node.filter_candidates
    original_generate = workflow_node.generate_notifications
    workflow_node.find_candidate_members = mock_find_candidates
    workflow_node.filter_candidates = mock_filter_candidates
    workflow_node.generate_notifications = mock_generate_notifications
    try:
        state = _state(unanswered_posts=[_post(item) for item in case.get("posts", [])])
        result = await workflow_node._process_each_post(state)
    finally:
        workflow_node.find_candidate_members = original_find
        workflow_node.filter_candidates = original_filter
        workflow_node.generate_notifications = original_generate

    notifications = result.get("notifications_sent", [])
    skipped = int(result.get("notifications_skipped", 0))
    reasons = list(result.get("notification_skip_reasons", []))
    failures: list[str] = []
    if len(notifications) != int(case.get("expected_notifications", 0)):
        failures.append(f"notifications={len(notifications)} expected {case.get('expected_notifications')}")
    if skipped != int(case.get("expected_skipped", 0)):
        failures.append(f"skipped={skipped} expected {case.get('expected_skipped')}")
    expected_reason = case.get("expected_skip_reason_contains")
    if expected_reason and not any(expected_reason in reason for reason in reasons):
        failures.append(f"missing skip reason containing {expected_reason!r}")

    return _result(case, failures, {"notifications": len(notifications), "skipped": skipped, "skipReasons": reasons})


async def _run(cases_path: Path, output_path: Path) -> dict[str, Any]:
    payload = _load_cases(cases_path)
    results = {
        "filterCandidates": [await _evaluate_filter_case(case) for case in payload.get("filter_cases", [])],
        "generateNotifications": [
            await _evaluate_notification_case(case) for case in payload.get("notification_cases", [])
        ],
        "sendNotifications": [await _evaluate_send_case(case) for case in payload.get("send_cases", [])],
        "processPosts": [await _evaluate_process_case(case) for case in payload.get("process_cases", [])],
    }
    flat_results = [item for group in results.values() for item in group]
    passed = sum(1 for result in flat_results if result["status"] == "passed")
    failed = len(flat_results) - passed
    try:
        cases_label = str(cases_path.resolve().relative_to(ROOT))
    except ValueError:
        cases_label = str(cases_path)

    report = {
        "suite": "engagement_deterministic_contract",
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
    parser = argparse.ArgumentParser(description="Run engagement deterministic contract evals.")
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
