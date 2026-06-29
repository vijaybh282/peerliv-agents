from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.prototypes.semantic_posts.hybrid import hybrid_merge_results
from app.prototypes.semantic_posts.internal_api import fetch_current_search
from app.prototypes.semantic_posts.service import semantic_search_posts

DEFAULT_BENCHMARK_FILE = ROOT / "evals" / "ragas_cases" / "post_search_comparison_queries.json"
DEFAULT_QUERIES = [
    "blood sugar and diet",
    "sleep issues",
    "thyroid tiredness",
    "PCOS hair fall",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare current internal post search, Qdrant semantic search, "
            "and an experimental hybrid merge."
        )
    )
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        default=DEFAULT_BENCHMARK_FILE,
        help="JSON benchmark file with a top-level cases array.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Ad hoc query. May be specified multiple times. Overrides the benchmark file.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--hybrid-fetch-k",
        type=int,
        default=None,
        help="Fetch this many results from each source before merging. Defaults to top-k.",
    )
    parser.add_argument(
        "--community-id",
        default=None,
        help="Override community/category slug for every case in this run.",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="Override PEERLIV_API_BASE for this run, for example http://localhost:5169.",
    )
    parser.add_argument(
        "--semantic-review-score",
        type=float,
        default=0.72,
        help="Score used only for review flags. Results are not filtered.",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Reciprocal-rank-fusion k value. Higher values make rank differences gentler.",
    )
    parser.add_argument(
        "--current-weight",
        type=float,
        default=1.0,
        help="Hybrid weight for current search ranks.",
    )
    parser.add_argument(
        "--qdrant-weight",
        type=float,
        default=1.0,
        help="Hybrid weight for Qdrant semantic ranks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON report to stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print a Markdown report to stdout.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Write the full JSON report to this file.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Write a Markdown report to this file.",
    )
    parser.add_argument(
        "--show-excerpts",
        action="store_true",
        help="Include result excerpts in console output.",
    )
    return parser.parse_args()


def _case_from_query(query: str, index: int) -> dict[str, Any]:
    return {
        "id": f"adhoc_{index}",
        "name": query,
        "query": query,
        "communityId": None,
        "tags": ["adhoc"],
        "notes": "",
    }


def load_cases(path: Path, queries: list[str] | None) -> list[dict[str, Any]]:
    if queries:
        return [_case_from_query(query, index) for index, query in enumerate(queries, start=1)]

    if not path.exists():
        return [_case_from_query(query, index) for index, query in enumerate(DEFAULT_QUERIES, start=1)]

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    raw_cases = data.get("cases", data) if isinstance(data, dict) else data
    cases: list[dict[str, Any]] = []
    for index, raw_case in enumerate(raw_cases, start=1):
        query = str(raw_case.get("query") or "").strip()
        if not query:
            continue

        cases.append(
            {
                "id": str(raw_case.get("id") or f"case_{index}"),
                "name": str(raw_case.get("name") or query),
                "query": query,
                "communityId": raw_case.get("communityId") or raw_case.get("community_id"),
                "tags": list(raw_case.get("tags") or []),
                "notes": str(raw_case.get("notes") or ""),
                "expectedNoResults": bool(raw_case.get("expectedNoResults", False)),
                "manualAnnotation": str(raw_case.get("manualAnnotation") or ""),
            }
        )

    return cases


def _result_id_set(items: list[dict[str, Any]]) -> set[str]:
    return {str(item.get("postId")) for item in items if item.get("postId") is not None}


def _compact_result(
    item: dict[str, Any],
    *,
    include_score: bool,
    include_hybrid: bool = False,
) -> dict[str, Any]:
    result = {
        "postId": item.get("postId"),
        "title": item.get("title"),
        "excerpt": item.get("excerpt"),
        "communityId": item.get("communityId"),
        "communityName": item.get("communityName"),
        "categoryId": item.get("categoryId"),
        "categoryName": item.get("categoryName"),
        "tags": item.get("tags", []),
        "createdAt": item.get("createdAt"),
    }
    if include_score:
        result["score"] = item.get("score")
    if include_hybrid:
        result.update(
            {
                "source": item.get("source"),
                "sources": item.get("sources"),
                "hybridRank": item.get("hybridRank"),
                "hybridScore": item.get("hybridScore"),
                "currentRank": item.get("currentRank"),
                "qdrantRank": item.get("qdrantRank"),
                "qdrantScore": item.get("qdrantScore"),
            }
        )
    return {key: value for key, value in result.items() if value not in (None, "", [])}


def analyze_comparison(
    *,
    case: dict[str, Any],
    current: list[dict[str, Any]],
    semantic: list[dict[str, Any]],
    hybrid: list[dict[str, Any]],
    semantic_review_score: float,
) -> dict[str, Any]:
    current_ids = _result_id_set(current)
    semantic_ids = _result_id_set(semantic)
    hybrid_ids = _result_id_set(hybrid)
    overlap_ids = sorted(current_ids & semantic_ids)
    current_only_ids = sorted(current_ids - semantic_ids)
    semantic_only_ids = sorted(semantic_ids - current_ids)
    hybrid_only_vs_current_ids = sorted(hybrid_ids - current_ids)
    hybrid_only_vs_qdrant_ids = sorted(hybrid_ids - semantic_ids)
    expected_no_results = bool(case.get("expectedNoResults", False))
    top_semantic_score = semantic[0].get("score") if semantic else None
    top_hybrid_source = hybrid[0].get("source") if hybrid else None
    semantic_confident = (
        top_semantic_score is not None
        and float(top_semantic_score) >= semantic_review_score
    )
    strong_semantic_results = [
        item for item in semantic if float(item.get("score") or 0) >= semantic_review_score
    ]
    hybrid_both_source_count = sum(1 for item in hybrid if item.get("source") == "both")

    flags: list[str] = []
    if not current:
        flags.append("current_no_result")
    if not semantic:
        flags.append("qdrant_no_result")
    if not hybrid:
        flags.append("hybrid_no_result")
    if current and not semantic:
        flags.append("semantic_miss_candidate")
    if semantic and top_semantic_score is not None and float(top_semantic_score) < semantic_review_score:
        flags.append("weak_semantic_score")
    if hybrid_both_source_count:
        flags.append("hybrid_contains_consensus_results")
        if not semantic_confident:
            flags.append("weak_hybrid_consensus")

    suggested_annotation = "review_needed"
    if expected_no_results:
        if current:
            flags.append("current_false_positive_candidate")
        if semantic:
            flags.append("qdrant_false_positive_candidate")
        if hybrid:
            flags.append("hybrid_false_positive_candidate")
        suggested_annotation = (
            "both_weak"
            if not current or not semantic_confident
            else "review_needed"
        )
    elif not current and semantic:
        flags.append("semantic_gain_candidate")
        suggested_annotation = "qdrant_better" if semantic_confident else "review_needed"
    elif current and not semantic:
        suggested_annotation = "current_better"
    elif current and semantic:
        if overlap_ids:
            flags.append("overlap_found")
        if semantic_only_ids and strong_semantic_results:
            flags.append("semantic_gain_candidate")
        if current_only_ids:
            flags.append("current_unique_results")
        if hybrid and top_hybrid_source == "both" and semantic_confident:
            flags.append("hybrid_consensus_top_result")
            suggested_annotation = "hybrid_better"
        elif hybrid_both_source_count and semantic_only_ids and semantic_confident:
            suggested_annotation = "hybrid_better"
        elif overlap_ids:
            suggested_annotation = "both_good" if semantic_confident else "review_needed"
        else:
            suggested_annotation = "mixed"
    else:
        suggested_annotation = "both_weak"

    return {
        "currentNoResult": not current,
        "qdrantNoResult": not semantic,
        "overlapCount": len(overlap_ids),
        "overlapPostIds": overlap_ids,
        "currentOnlyPostIds": current_only_ids,
        "qdrantOnlyPostIds": semantic_only_ids,
        "hybridOnlyVsCurrentPostIds": hybrid_only_vs_current_ids,
        "hybridOnlyVsQdrantPostIds": hybrid_only_vs_qdrant_ids,
        "hybridBothSourceCount": hybrid_both_source_count,
        "hybridTopSource": top_hybrid_source,
        "semanticConfident": semantic_confident,
        "qdrantTopScore": top_semantic_score,
        "semanticReviewScore": semantic_review_score,
        "flags": flags,
        "suggestedAnnotation": suggested_annotation,
        "manualAnnotation": case.get("manualAnnotation") or "",
    }


async def compare_case(
    *,
    case: dict[str, Any],
    top_k: int,
    hybrid_fetch_k: int,
    community_override: str | None,
    semantic_review_score: float,
    rrf_k: int,
    current_weight: float,
    qdrant_weight: float,
) -> dict[str, Any]:
    community_id = community_override if community_override is not None else case.get("communityId")
    trace_id = f"qdrant-compare-{uuid.uuid4().hex[:8]}"

    current_started_at = time.perf_counter()
    current = await fetch_current_search(
        query=case["query"],
        limit=hybrid_fetch_k,
        community_id=community_id,
        trace_id=trace_id,
    )
    current_latency_ms = round((time.perf_counter() - current_started_at) * 1000)

    semantic_started_at = time.perf_counter()
    semantic_results = semantic_search_posts(
        query=case["query"],
        top_k=hybrid_fetch_k,
        community_id=community_id,
    )
    semantic_latency_ms = round((time.perf_counter() - semantic_started_at) * 1000)
    semantic = [item.to_dict() for item in semantic_results]
    hybrid_started_at = time.perf_counter()
    hybrid = hybrid_merge_results(
        current_results=current,
        qdrant_results=semantic,
        limit=top_k,
        rrf_k=rrf_k,
        current_weight=current_weight,
        qdrant_weight=qdrant_weight,
    )
    hybrid_latency_ms = round((time.perf_counter() - hybrid_started_at) * 1000)

    analysis = analyze_comparison(
        case=case,
        current=current,
        semantic=semantic,
        hybrid=hybrid,
        semantic_review_score=semantic_review_score,
    )

    return {
        "caseId": case["id"],
        "name": case["name"],
        "query": case["query"],
        "communityId": community_id,
        "tags": case.get("tags", []),
        "notes": case.get("notes", ""),
        "expectedNoResults": bool(case.get("expectedNoResults", False)),
        "traceId": trace_id,
        "currentSearch": {
            "count": min(len(current), top_k),
            "fetchedCount": len(current),
            "latencyMs": current_latency_ms,
            "noResult": not current,
            "results": [
                _compact_result(item, include_score=False) for item in current[:top_k]
            ],
        },
        "qdrantSemantic": {
            "count": min(len(semantic), top_k),
            "fetchedCount": len(semantic),
            "latencyMs": semantic_latency_ms,
            "noResult": not semantic,
            "topScore": analysis["qdrantTopScore"],
            "results": [
                _compact_result(item, include_score=True) for item in semantic[:top_k]
            ],
        },
        "hybridMerged": {
            "count": len(hybrid),
            "latencyMs": hybrid_latency_ms,
            "noResult": not hybrid,
            "strategy": "reciprocal_rank_fusion",
            "rrfK": rrf_k,
            "currentWeight": current_weight,
            "qdrantWeight": qdrant_weight,
            "results": [
                _compact_result(item, include_score=False, include_hybrid=True)
                for item in hybrid
            ],
        },
        "analysis": analysis,
    }


def summarize_report(comparisons: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "caseCount": len(comparisons),
        "currentNoResult": 0,
        "qdrantNoResult": 0,
        "hybridNoResult": 0,
        "semanticGainCandidates": 0,
        "falsePositiveCandidates": 0,
        "hybridFalsePositiveCandidates": 0,
        "reviewNeeded": 0,
        "bothGood": 0,
        "bothWeak": 0,
        "qdrantBetter": 0,
        "currentBetter": 0,
        "hybridBetter": 0,
        "mixed": 0,
    }

    for comparison in comparisons:
        analysis = comparison["analysis"]
        flags = set(analysis["flags"])
        annotation = analysis["suggestedAnnotation"]
        summary["currentNoResult"] += int(analysis["currentNoResult"])
        summary["qdrantNoResult"] += int(analysis["qdrantNoResult"])
        summary["hybridNoResult"] += int("hybrid_no_result" in flags)
        summary["semanticGainCandidates"] += int("semantic_gain_candidate" in flags)
        summary["falsePositiveCandidates"] += int(
            "qdrant_false_positive_candidate" in flags
            or "current_false_positive_candidate" in flags
            or "hybrid_false_positive_candidate" in flags
        )
        summary["hybridFalsePositiveCandidates"] += int(
            "hybrid_false_positive_candidate" in flags
        )
        summary["reviewNeeded"] += int(annotation == "review_needed")
        summary["bothGood"] += int(annotation == "both_good")
        summary["bothWeak"] += int(annotation == "both_weak")
        summary["qdrantBetter"] += int(annotation == "qdrant_better")
        summary["currentBetter"] += int(annotation == "current_better")
        summary["hybridBetter"] += int(annotation == "hybrid_better")
        summary["mixed"] += int(annotation == "mixed")

    return summary


def build_report(
    *,
    benchmark_file: Path,
    top_k: int,
    hybrid_fetch_k: int,
    semantic_review_score: float,
    rrf_k: int,
    current_weight: float,
    qdrant_weight: float,
    comparisons: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "runId": f"post-search-compare-{uuid.uuid4().hex[:8]}",
        "generatedAt": datetime.now(UTC).isoformat(),
        "benchmarkFile": str(benchmark_file),
        "apiBase": settings.peerliv_api_base,
        "qdrantCollection": settings.qdrant_posts_collection,
        "topK": top_k,
        "hybridFetchK": hybrid_fetch_k,
        "semanticReviewScore": semantic_review_score,
        "hybridStrategy": {
            "name": "reciprocal_rank_fusion",
            "rrfK": rrf_k,
            "currentWeight": current_weight,
            "qdrantWeight": qdrant_weight,
        },
        "summary": summarize_report(comparisons),
        "comparisons": comparisons,
    }


def _format_result_line(
    index: int,
    item: dict[str, Any],
    *,
    include_score: bool,
    include_hybrid: bool = False,
) -> str:
    score = ""
    if include_score and item.get("score") is not None:
        score = f" score={float(item['score']):.4f}"
    if include_hybrid and item.get("hybridScore") is not None:
        score = (
            f" hybrid={float(item['hybridScore']):.4f}"
            f" source={item.get('source')}"
            f" currentRank={item.get('currentRank') or '-'}"
            f" qdrantRank={item.get('qdrantRank') or '-'}"
        )
    community = item.get("communityName") or item.get("categoryName") or "unknown"
    return f"{index}. postId={item.get('postId')}{score} [{community}] {item.get('title')}"


def print_console_report(report: dict[str, Any], *, show_excerpts: bool) -> None:
    summary = report["summary"]
    print(
        "Compared "
        f"{summary['caseCount']} queries | "
        f"semantic_gain={summary['semanticGainCandidates']} | "
        f"hybrid_better={summary['hybridBetter']} | "
        f"false_positive_candidates={summary['falsePositiveCandidates']} | "
        f"review_needed={summary['reviewNeeded']}"
    )

    for comparison in report["comparisons"]:
        analysis = comparison["analysis"]
        community = comparison.get("communityId") or "all"
        print(f"\n[{comparison['caseId']}] {comparison['query']} (community={community})")
        print(
            "Flags: "
            f"{', '.join(analysis['flags']) or 'none'} | "
            f"suggested={analysis['suggestedAnnotation']} | "
            f"overlap={analysis['overlapCount']}"
        )

        print("Current search:")
        if comparison["currentSearch"]["noResult"]:
            print("  No current-search results.")
        for index, item in enumerate(comparison["currentSearch"]["results"], start=1):
            print(f"  {_format_result_line(index, item, include_score=False)}")
            if show_excerpts and item.get("excerpt"):
                print(f"     {item['excerpt']}")

        print("Qdrant semantic search:")
        if comparison["qdrantSemantic"]["noResult"]:
            print("  No semantic results.")
        for index, item in enumerate(comparison["qdrantSemantic"]["results"], start=1):
            print(f"  {_format_result_line(index, item, include_score=True)}")
            if show_excerpts and item.get("excerpt"):
                print(f"     {item['excerpt']}")

        print("Hybrid merged search:")
        if comparison["hybridMerged"]["noResult"]:
            print("  No hybrid results.")
        for index, item in enumerate(comparison["hybridMerged"]["results"], start=1):
            print(
                "  "
                + _format_result_line(
                    index,
                    item,
                    include_score=False,
                    include_hybrid=True,
                )
            )
            if show_excerpts and item.get("excerpt"):
                print(f"     {item['excerpt']}")


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PeerLiv Search Comparison Report",
        "",
        f"- Run ID: `{report['runId']}`",
        f"- Generated: `{report['generatedAt']}`",
        f"- Benchmark: `{report['benchmarkFile']}`",
        f"- API base: `{report['apiBase']}`",
        f"- Qdrant collection: `{report['qdrantCollection']}`",
        f"- Top K: `{report['topK']}`",
        f"- Hybrid fetch K: `{report['hybridFetchK']}`",
        (
            "- Hybrid strategy: "
            f"`{report['hybridStrategy']['name']}` "
            f"(rrfK={report['hybridStrategy']['rrfK']}, "
            f"currentWeight={report['hybridStrategy']['currentWeight']}, "
            f"qdrantWeight={report['hybridStrategy']['qdrantWeight']})"
        ),
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "## Cases", ""])
    for comparison in report["comparisons"]:
        analysis = comparison["analysis"]
        community = comparison.get("communityId") or "all"
        lines.extend(
            [
                f"### {comparison['caseId']}: {comparison['name']}",
                "",
                f"- Query: `{comparison['query']}`",
                f"- Community: `{community}`",
                f"- Suggested annotation: `{analysis['suggestedAnnotation']}`",
                f"- Flags: `{', '.join(analysis['flags']) or 'none'}`",
                f"- Overlap count: `{analysis['overlapCount']}`",
                "",
                "| Rank | Current search | Qdrant semantic | Hybrid merged |",
                "|---:|---|---|---|",
            ]
        )

        current_results = comparison["currentSearch"]["results"]
        semantic_results = comparison["qdrantSemantic"]["results"]
        hybrid_results = comparison["hybridMerged"]["results"]
        row_count = max(len(current_results), len(semantic_results), len(hybrid_results), 1)
        for index in range(row_count):
            current = current_results[index] if index < len(current_results) else None
            semantic = semantic_results[index] if index < len(semantic_results) else None
            hybrid = hybrid_results[index] if index < len(hybrid_results) else None
            current_text = _markdown_result_cell(current, include_score=False)
            semantic_text = _markdown_result_cell(semantic, include_score=True)
            hybrid_text = _markdown_result_cell(
                hybrid,
                include_score=False,
                include_hybrid=True,
            )
            lines.append(
                f"| {index + 1} | {current_text} | {semantic_text} | {hybrid_text} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _markdown_result_cell(
    item: dict[str, Any] | None,
    *,
    include_score: bool,
    include_hybrid: bool = False,
) -> str:
    if not item:
        return "No result"

    score = ""
    if include_score and item.get("score") is not None:
        score = f" score={float(item['score']):.4f}"
    if include_hybrid and item.get("hybridScore") is not None:
        score = (
            f" hybrid={float(item['hybridScore']):.4f}"
            f" source={item.get('source')}"
            f" currentRank={item.get('currentRank') or '-'}"
            f" qdrantRank={item.get('qdrantRank') or '-'}"
        )
    community = item.get("communityName") or item.get("categoryName") or "unknown"
    title = str(item.get("title") or "").replace("|", "\\|")
    post_id = item.get("postId")
    return f"`{post_id}`{score}<br>{title}<br><small>{community}</small>"


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


async def main() -> None:
    args = parse_args()
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")

    cases = load_cases(args.benchmark_file, args.queries)
    if not cases:
        print("No benchmark cases found.", file=sys.stderr)
        raise SystemExit(2)

    hybrid_fetch_k = args.hybrid_fetch_k or args.top_k
    try:
        comparisons = [
            await compare_case(
                case=case,
                top_k=args.top_k,
                hybrid_fetch_k=hybrid_fetch_k,
                community_override=args.community_id,
                semantic_review_score=args.semantic_review_score,
                rrf_k=args.rrf_k,
                current_weight=args.current_weight,
                qdrant_weight=args.qdrant_weight,
            )
            for case in cases
        ]
    except RuntimeError as exc:
        print(f"Search comparison failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    report = build_report(
        benchmark_file=args.benchmark_file,
        top_k=args.top_k,
        hybrid_fetch_k=hybrid_fetch_k,
        semantic_review_score=args.semantic_review_score,
        rrf_k=args.rrf_k,
        current_weight=args.current_weight,
        qdrant_weight=args.qdrant_weight,
        comparisons=comparisons,
    )

    if args.output_json:
        write_text(args.output_json, json.dumps(report, indent=2))
    if args.output_markdown:
        write_text(args.output_markdown, to_markdown(report))

    if args.json:
        print(json.dumps(report, indent=2))
    elif args.markdown:
        print(to_markdown(report))
    else:
        print_console_report(report, show_excerpts=args.show_excerpts)


if __name__ == "__main__":
    asyncio.run(main())
