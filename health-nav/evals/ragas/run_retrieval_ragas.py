import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.graph.workflow import run_workflow  # noqa: E402
from app.schemas.chat import ChatRequest, ConversationTurnContext  # noqa: E402
from app.services.mode_followups import parse_search_results  # noqa: E402


DEFAULT_CASES_PATH = Path(__file__).resolve().parents[1] / "ragas_cases" / "retrieval_ragas_cases.json"
DEFAULT_METRICS = ["faithfulness", "context_precision"]


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PeerLiv retrieval/search evals with RAGAS metrics."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--case", dest="case_id", help="Run one retrieval eval case by id.")
    parser.add_argument("--category", help="Run cases in one category.")
    parser.add_argument(
        "--tag",
        help="Run cases containing one tag, e.g. current_search or benchmark_candidate.",
    )
    parser.add_argument(
        "--mode",
        choices=["static", "workflow", "endpoint"],
        default="static",
        help="static uses saved answer/contexts; workflow and endpoint call the current agent.",
    )
    parser.add_argument(
        "--retrieval-mode",
        default="current_search",
        help="Label for comparison reports, e.g. current_search, improved_search, hybrid_retrieval.",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated RAGAS metrics. Default: faithfulness,context_precision.",
    )
    parser.add_argument(
        "--endpoint-url",
        default="http://localhost:8000/v1/agent/chat",
        help="Agent chat URL for --mode endpoint.",
    )
    parser.add_argument("--user-id", default="eval-user")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--require-ragas",
        action="store_true",
        help="Fail if RAGAS is unavailable. By default deterministic checks still run.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Run deterministic retrieval checks only without invoking RAGAS or an eval LLM.",
    )
    parser.add_argument(
        "--show-logs",
        action="store_true",
        help="Show application logs while evals run.",
    )
    args = parser.parse_args()
    args.eval_run_id = f"retrieval-{uuid.uuid4().hex[:8]}"

    if not args.show_logs:
        logging.disable(logging.CRITICAL)

    cases = filter_cases(load_cases(args.cases), args)
    if not cases:
        print("No retrieval eval cases matched the selected filters.")
        return 2

    results: list[dict[str, Any]] = []
    for case in cases:
        result = await run_case(case, args)
        results.append(result)
        print(format_result(result))
        if args.fail_fast and result["status"] == "failed":
            break

    passed = sum(1 for result in results if result["status"] == "passed")
    failed = sum(1 for result in results if result["status"] == "failed")
    skipped = sum(1 for result in results if result["status"] == "skipped")
    print(f"\nSummary: {passed}/{len(results)} passed, {failed} failed, {skipped} skipped")
    print(format_metric_summary(results))

    if args.json_output:
        args.json_output.write_text(
            json.dumps(
                {
                    "eval_run_id": args.eval_run_id,
                    "retrieval_mode": args.retrieval_mode,
                    "metrics": selected_metric_names(args),
                    "passed": passed,
                    "failed": failed,
                    "skipped": skipped,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if failed == 0 else 1


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return normalize_cases_payload(payload)


def normalize_cases_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [normalize_case(case) for case in payload]

    if isinstance(payload, dict):
        if isinstance(payload.get("items"), list):
            return [normalize_exported_benchmark_item(item) for item in payload["items"]]
        if isinstance(payload.get("cases"), list):
            return [normalize_case(case) for case in payload["cases"]]

    raise ValueError(
        "Retrieval eval cases file must contain a JSON array or a benchmark export object with items."
    )


def normalize_exported_benchmark_item(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("Benchmark export items must be JSON objects.")

    raw_case = item.get("ragasCase") or item.get("ragas_case")
    if isinstance(raw_case, dict):
        case = dict(raw_case)
    else:
        case = {
            "id": item.get("benchmarkCaseId") or item.get("benchmark_case_id"),
            "name": item.get("benchmarkLabel") or item.get("benchmark_label"),
            "query": item.get("originalUserQuery") or item.get("original_user_query"),
            "retrieval_mode": item.get("mode") or item.get("retrieval_mode"),
            "category": item.get("benchmarkLabel") or item.get("benchmark_label"),
            "tags": item.get("benchmarkLabels") or item.get("benchmark_labels") or [],
            "reference": item.get("expectedNotes") or item.get("expected_notes") or "",
            "answer": item.get("generatedSearchResponse") or item.get("generated_search_response") or "",
            "contexts": item.get("contexts") or [],
            "source_trace_id": item.get("sourceTraceId") or item.get("source_trace_id"),
            "conversation_id": item.get("conversationId") or item.get("conversation_id"),
            "benchmark_labels": item.get("benchmarkLabels") or item.get("benchmark_labels") or [],
        }

    labels = list(
        case.get("benchmark_labels")
        or item.get("benchmarkLabels")
        or item.get("benchmark_labels")
        or []
    )
    tags = list(case.get("tags") or [])
    for tag in [*labels, "benchmark_candidate"]:
        if tag and tag not in tags:
            tags.append(tag)

    case.setdefault("source_trace_id", item.get("sourceTraceId") or item.get("source_trace_id"))
    case.setdefault("conversation_id", item.get("conversationId") or item.get("conversation_id"))
    case.setdefault("benchmark_labels", labels)
    case["tags"] = tags
    return normalize_case(case)


def normalize_case(case: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise ValueError("Retrieval eval cases must be JSON objects.")

    normalized = dict(case)
    labels = set(normalized.get("benchmark_labels") or [])
    tags = list(normalized.get("tags") or [])
    if "no_result" in labels or "no_result" in tags:
        normalized.setdefault("expected_no_results", True)
        normalized.setdefault("min_contexts", 0)
    normalized.setdefault("contexts", [])
    normalized.setdefault("answer", "")
    return normalized


def filter_cases(cases: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.case_id:
        cases = [case for case in cases if case.get("id") == args.case_id]
    if args.category:
        cases = [case for case in cases if case.get("category") == args.category]
    if args.tag:
        cases = [case for case in cases if args.tag in set(case.get("tags") or [])]
    return cases


async def run_case(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    actual = await build_actual_sample(case, args)
    deterministic_failures = evaluate_deterministic(case, actual)
    ragas_scores: dict[str, float | None] = {}
    ragas_error: str | None = None
    ragas_skipped = False

    if args.skip_ragas:
        ragas_skipped = True
    elif actual["contexts"]:
        try:
            ragas_scores = run_ragas_evaluation(
                case,
                actual,
                selected_metric_names(args),
            )
        except RagasUnavailableError as exc:
            ragas_error = str(exc)
            ragas_skipped = True
            if args.require_ragas:
                deterministic_failures.append(ragas_error)
        except Exception as exc:
            ragas_error = f"ragas_error: {type(exc).__name__}: {exc}"
            deterministic_failures.append(ragas_error)
    else:
        ragas_skipped = True

    metric_failures = evaluate_metric_thresholds(case, ragas_scores)
    failures = [*deterministic_failures, *metric_failures]
    latency_ms = None if args.mode == "static" else round((time.perf_counter() - started) * 1000)
    status = "passed" if not failures else "failed"

    if ragas_skipped and not failures and not actual["contexts"] and not case.get("expected_no_results"):
        status = "skipped"

    return {
        "id": case.get("id"),
        "name": case.get("name"),
        "category": case.get("category"),
        "tags": case.get("tags") or [],
        "retrieval_mode": args.retrieval_mode,
        "status": status,
        "passed": status == "passed",
        "failures": failures,
        "ragas_scores": ragas_scores,
        "ragas_skipped": ragas_skipped,
        "ragas_error": ragas_error,
        "context_count": len(actual["contexts"]),
        "answer_length": len(actual["answer"] or ""),
        "latency_ms": latency_ms,
        "actual": {
            "trace_id": actual.get("trace_id"),
            "intent": actual.get("intent"),
            "agent_name": actual.get("agent_name"),
            "tool_usage": actual.get("tool_usage") or [],
            "contexts": actual["contexts"],
            "answer": actual["answer"],
        },
    }


async def build_actual_sample(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "static":
        return {
            "trace_id": None,
            "intent": "search_posts",
            "agent_name": "StaticRetrievalCase",
            "answer": case.get("answer") or "",
            "contexts": list(case.get("contexts") or []),
            "tool_usage": [],
        }

    request = ChatRequest(
        userId=args.user_id,
        message=case["query"],
        communityId=case.get("community_id"),
        conversationId=f"ragas-{case.get('id')}-{uuid.uuid4().hex[:8]}",
        recentContext=build_recent_context(case),
    )

    if args.mode == "endpoint":
        return await invoke_endpoint(request, case, args)

    langsmith_tags = [
        "eval",
        "suite:retrieval-ragas",
        f"retrieval:{args.retrieval_mode}",
    ]
    if case.get("category"):
        langsmith_tags.append(f"category:{case['category']}")

    result = await run_workflow(
        request,
        trace_id=f"ragas-{uuid.uuid4().hex[:12]}",
        langsmith_trace_kind="eval",
        langsmith_tags=langsmith_tags,
        langsmith_metadata=build_langsmith_metadata(case, args, "workflow"),
    )

    return {
        "trace_id": result.trace_id,
        "intent": result.intent,
        "agent_name": result.agent_name,
        "answer": result.response_text,
        "contexts": extract_contexts(result.response_text) or extract_case_contexts(case),
        "tool_usage": result.tool_usage,
    }


def build_recent_context(case: dict[str, Any]) -> ConversationTurnContext | None:
    context = case.get("recent_context")
    if not isinstance(context, dict):
        return None

    return ConversationTurnContext(
        traceId=context.get("trace_id") or "ragas-previous-trace",
        conversationId=context.get("conversation_id") or "ragas-conversation",
        userMessage=context.get("user_message"),
        assistantResponse=context.get("assistant_response"),
        intent=context.get("intent"),
        agentName=context.get("agent_name"),
        steps=context.get("steps") or [],
        toolUsage=context.get("tool_usage") or [],
    )


async def invoke_endpoint(
    request: ChatRequest,
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "x-langsmith-trace-kind": "eval",
        "x-langsmith-eval-suite": "retrieval-ragas",
        "x-langsmith-eval-case-id": str(case.get("id") or ""),
        "x-langsmith-eval-category": str(case.get("category") or "retrieval"),
        "x-langsmith-eval-run-id": args.eval_run_id,
    }
    if settings.service_token:
        headers["x-service-token"] = settings.service_token

    async with httpx.AsyncClient(timeout=60.0, verify=False) as client:
        response = await client.post(
            args.endpoint_url,
            json=request.model_dump(by_alias=True),
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

    answer = data.get("response") or ""
    return {
        "trace_id": data.get("traceId") or data.get("trace_id"),
        "intent": data.get("intent"),
        "agent_name": data.get("agentName") or data.get("agent_name"),
        "answer": answer,
        "contexts": extract_contexts(answer) or extract_case_contexts(case),
        "tool_usage": data.get("toolUsage") or data.get("tool_usage") or [],
    }


def extract_contexts(answer: str) -> list[str]:
    results = parse_search_results(answer)
    contexts = []
    for result in results:
        community = f" Community: {result.community}." if result.community else ""
        contexts.append(f"{result.title}: {result.excerpt}.{community}")
    return contexts


def extract_case_contexts(case: dict[str, Any]) -> list[str]:
    if case.get("contexts"):
        return list(case.get("contexts") or [])

    context = case.get("recent_context")
    if not isinstance(context, dict):
        return []

    return extract_contexts(context.get("assistant_response") or "")


def run_ragas_evaluation(
    case: dict[str, Any],
    actual: dict[str, Any],
    metrics: list[str],
) -> dict[str, float | None]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        raise RagasUnavailableError(
            "RAGAS is not installed. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    metric_map = {
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "answer_relevancy": answer_relevancy,
    }
    selected = []
    for metric in metrics:
        if metric not in metric_map:
            raise ValueError(f"Unsupported RAGAS metric '{metric}'. Supported: {', '.join(metric_map)}")
        selected.append(metric_map[metric])

    dataset = Dataset.from_list([
        {
            "question": case["query"],
            "answer": actual["answer"],
            "contexts": actual["contexts"],
            "ground_truth": case.get("reference") or "",
            "reference": case.get("reference") or "",
        }
    ])
    result = evaluate(dataset, metrics=selected, llm=get_ragas_llm())
    return normalize_ragas_scores(result, metrics)


def get_ragas_llm():
    from app.services.llm import get_llm

    return get_llm()


def normalize_ragas_scores(result: Any, metrics: list[str]) -> dict[str, float | None]:
    try:
        dataframe = result.to_pandas()
        row = dataframe.iloc[0].to_dict()
    except Exception:
        row = dict(result)

    scores: dict[str, float | None] = {}
    for metric in metrics:
        raw = row.get(metric)
        try:
            scores[metric] = None if raw is None else round(float(raw), 4)
        except (TypeError, ValueError):
            scores[metric] = None
    return scores


def evaluate_deterministic(case: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    context_count = len(actual["contexts"])
    min_contexts = int(case.get("min_contexts", 1))

    if context_count < min_contexts:
        failures.append(f"context_count expected at least {min_contexts}, got {context_count}")

    if case.get("expected_no_results"):
        if context_count != 0:
            failures.append(f"expected no results, got {context_count} contexts")
        if "no matching" not in (actual["answer"] or "").lower():
            failures.append("expected no-result answer to acknowledge no matching posts")

    haystack = " ".join(actual["contexts"]).lower()
    expected_any = [str(value).lower() for value in case.get("expected_context_terms_any", [])]
    if expected_any and not any(value in haystack for value in expected_any):
        failures.append(f"contexts missing any expected term: {expected_any}")

    return failures


def evaluate_metric_thresholds(
    case: dict[str, Any],
    scores: dict[str, float | None],
) -> list[str]:
    failures: list[str] = []
    thresholds = case.get("thresholds") or {}
    for metric, threshold in thresholds.items():
        if metric not in scores:
            continue
        score = scores.get(metric)
        if score is None:
            failures.append(f"{metric} score unavailable")
        elif score < float(threshold):
            failures.append(f"{metric} expected >= {threshold}, got {score}")
    return failures


def selected_metric_names(args: argparse.Namespace) -> list[str]:
    return [metric.strip() for metric in args.metrics.split(",") if metric.strip()]


def build_langsmith_metadata(
    case: dict[str, Any],
    args: argparse.Namespace,
    invocation: str,
) -> dict[str, Any]:
    return {
        "eval_suite": "retrieval-ragas",
        "eval_case_id": case.get("id"),
        "eval_case_name": case.get("name"),
        "eval_category": case.get("category"),
        "eval_mode": args.mode,
        "eval_invocation": invocation,
        "eval_run_id": args.eval_run_id,
        "retrieval_mode": args.retrieval_mode,
    }


def format_result(result: dict[str, Any]) -> str:
    status = result["status"].upper()
    scores = format_scores(result["ragas_scores"])
    weak_flags = []
    if result["context_count"] == 0:
        weak_flags.append("no_contexts")
    if "benchmark_candidate" in result["tags"]:
        weak_flags.append("benchmark")

    suffix = f" scores: {scores}" if scores else ""
    flags = f" flags: {', '.join(weak_flags)}" if weak_flags else ""
    line = (
        f"[{status}] {result['id']} [{result['retrieval_mode']}/{result.get('category') or 'retrieval'}] "
        f"contexts={result['context_count']} latency={result['latency_ms']}ms{suffix}{flags}"
    )
    if result["failures"]:
        return f"{line}\n  failures: {'; '.join(result['failures'])}"
    if result["ragas_error"]:
        return f"{line}\n  ragas: {result['ragas_error']}"
    return line


def format_scores(scores: dict[str, float | None]) -> str:
    return ", ".join(
        f"{metric}={value if value is not None else 'n/a'}"
        for metric, value in scores.items()
    )


def format_metric_summary(results: list[dict[str, Any]]) -> str:
    metric_values: dict[str, list[float]] = {}
    for result in results:
        for metric, score in (result.get("ragas_scores") or {}).items():
            if score is not None:
                metric_values.setdefault(metric, []).append(score)

    lines: list[str] = []
    if metric_values:
        lines.append("\nMetric averages:")
        for metric, values in sorted(metric_values.items()):
            average = sum(values) / len(values)
            lines.append(f"  {metric}: {average:.3f} over {len(values)} scored case(s)")

    weak_cases = [
        result
        for result in results
        if result["context_count"] == 0 or "benchmark_candidate" in result["tags"]
    ]
    if weak_cases:
        lines.append("\nWeak/no-result benchmark cases:")
        for result in weak_cases:
            lines.append(f"  {result['id']}: contexts={result['context_count']} status={result['status']}")

    return "\n".join(lines)


class RagasUnavailableError(RuntimeError):
    pass


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
