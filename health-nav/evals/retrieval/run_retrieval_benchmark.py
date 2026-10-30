"""Measure peer post retrieval against the labelled golden set.

Runs the production search path (``search_posts``) for every query, so the numbers describe what
users get. It needs the same configuration as the service: Azure OpenAI embeddings and Qdrant,
plus the PeerLiv API for hybrid mode.

    python evals/retrieval/run_retrieval_benchmark.py run --label baseline
    python evals/retrieval/run_retrieval_benchmark.py run --label v2 --collection peerliv_peer_posts_v2
    python evals/retrieval/run_retrieval_benchmark.py compare reports/retrieval/baseline.json reports/retrieval/v2.json
    python evals/retrieval/run_retrieval_benchmark.py check reports/retrieval/baseline.json   # exit 1 if below thresholds.json

The labels in golden_set.json are a draft that needs a human review; see its ``meta`` block.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evals.retrieval.metrics import CaseOutcome, aggregate, evaluate_case  # noqa: E402

DEFAULT_GOLDEN = Path(__file__).with_name("golden_set.json")
DEFAULT_THRESHOLDS = Path(__file__).with_name("thresholds.json")
REPORT_DIR = ROOT / "reports" / "retrieval"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the benchmark against the live index.")
    run.add_argument("--label", required=True, help="Name for the report file, for example baseline.")
    run.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    run.add_argument("--collection", default=None, help="Qdrant collection to read. Defaults to QDRANT_POSTS_COLLECTION.")
    run.add_argument("--mode", choices=["semantic", "hybrid"], default="semantic")
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--min-score", type=float, default=None, help="Override SEMANTIC_MIN_SCORE for this run.")
    run.add_argument("--topic-weight", type=float, default=None, help="Override SEMANTIC_TOPIC_RERANK_WEIGHT (0 = cosine only).")
    run.add_argument("--no-dedupe", action="store_true", help="Turn off duplicate suppression for this run.")
    run.add_argument("--translate", action="store_true", help="Translate non-Latin-script queries to English first, as the chat workflow does.")
    run.add_argument("--llm-rerank", action="store_true", help="Reorder the closest candidates with the chat model.")
    run.add_argument("--keyword-weight", type=float, default=None, help="Override HYBRID_SEARCH_KEYWORD_WEIGHT (hybrid mode).")
    run.add_argument("--semantic-weight", type=float, default=None, help="Override HYBRID_SEARCH_QDRANT_WEIGHT (hybrid mode).")
    run.add_argument("--rrf-k", type=int, default=None, help="Override HYBRID_SEARCH_RRF_K (hybrid mode).")
    run.add_argument("--api-base", default=None, help="Override PEERLIV_API_BASE (hybrid mode reads keyword results from it).")
    run.add_argument("--only", default=None, help="Run only the case ids containing this text.")
    run.add_argument("--output-dir", default=str(REPORT_DIR))

    compare = sub.add_parser("compare", help="Compare two saved reports.")
    compare.add_argument("before")
    compare.add_argument("after")

    check = sub.add_parser("check", help="Fail (exit 1) if a saved report breaks the agreed minimums.")
    check.add_argument("report")
    check.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    check.add_argument("--summary-file", default=None, help="Also write a markdown summary here (for example $GITHUB_STEP_SUMMARY).")
    return parser


def load_golden(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


async def run_cases(
    cases: Sequence[dict[str, Any]], top_k: int, *, translate: bool = False
) -> tuple[list[CaseOutcome], list[dict[str, Any]]]:
    from app.services.query_language import prepare_message
    from app.tools.community_tools import search_posts

    outcomes: list[CaseOutcome] = []
    timings: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        query = case["query"]
        if translate:
            query = (await prepare_message(query)).text
        result = await search_posts(query, case.get("community"))
        latency_ms = round((time.perf_counter() - started) * 1000)
        titles = [str(item.get("title") or "") for item in result.items]
        outcomes.append(
            evaluate_case(
                case_id=case["id"],
                kind=case["kind"],
                result_titles=titles,
                relevant=case.get("relevant", []),
                also_relevant=case.get("alsoRelevant", []),
                top_k=top_k,
            )
        )
        timings.append({"id": case["id"], "latencyMs": latency_ms, "status": result.status})
    return outcomes, timings


def configure(args: argparse.Namespace) -> dict[str, Any]:
    from app.config import settings
    from app.prototypes.semantic_posts.cache import clear_semantic_search_caches

    if args.collection:
        settings.qdrant_posts_collection = args.collection
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")
    if args.min_score is not None:
        settings.semantic_min_score = args.min_score
    if args.topic_weight is not None:
        settings.semantic_topic_rerank_weight = args.topic_weight
    if args.no_dedupe:
        settings.semantic_dedupe_results = False
    # The benchmark measures ranking, so it does not ask the API which posts are visible.
    settings.semantic_validate_posts = False
    if args.llm_rerank:
        settings.semantic_llm_rerank_enabled = True
    if args.keyword_weight is not None:
        settings.hybrid_search_keyword_weight = args.keyword_weight
    if args.semantic_weight is not None:
        settings.hybrid_search_qdrant_weight = args.semantic_weight
    if args.rrf_k is not None:
        settings.hybrid_search_rrf_k = args.rrf_k
    settings.use_hybrid_search = args.mode == "hybrid"
    settings.semantic_final_top_k = args.top_k
    settings.hybrid_final_top_k = args.top_k
    clear_semantic_search_caches()
    return {
        "collection": settings.qdrant_posts_collection,
        "mode": args.mode,
        "topK": args.top_k,
        "minScore": settings.semantic_min_score,
        "topicRerankWeight": settings.semantic_topic_rerank_weight,
        "dedupe": settings.semantic_dedupe_results,
        "llmRerank": settings.semantic_llm_rerank_enabled,
        "translateQueries": bool(args.translate),
        "hybridKeywordWeight": settings.hybrid_search_keyword_weight,
        "hybridSemanticWeight": settings.hybrid_search_qdrant_weight,
        "hybridRrfK": settings.hybrid_search_rrf_k,
        "embeddingDeployment": settings.azure_openai_embedding_deployment,
    }


def missing_labelled_titles(cases: Sequence[dict[str, Any]]) -> list[str]:
    """Labelled titles that are not in the collection. A typo in a label would otherwise look
    like a retrieval failure, so these are reported before the run."""
    from app.config import settings
    from app.prototypes.semantic_posts.qdrant_store import create_client
    from evals.retrieval.metrics import normalize_title

    client = create_client(15.0)
    present: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_posts_collection,
            limit=256,
            offset=offset,
            with_payload=["title"],
            with_vectors=False,
        )
        present.update(normalize_title((point.payload or {}).get("title")) for point in points)
        if offset is None:
            break

    missing: list[str] = []
    for case in cases:
        for entry in [*case.get("relevant", []), *case.get("alsoRelevant", [])]:
            variants = [entry] if isinstance(entry, str) else list(entry)
            if not any(normalize_title(variant) in present for variant in variants):
                missing.append(f"{case['id']}: {variants[0]}")
    return missing


def print_report(report: dict[str, Any]) -> None:
    summary = report["summary"]
    config = report["config"]
    print(
        f"\n{report['label']}  |  {config['mode']}  |  collection={config['collection']}  |  top_k={config['topK']}  |  "
        f"min_score={config['minScore']}  |  topic_weight={config.get('topicRerankWeight')}  |  dedupe={config.get('dedupe')}"
    )
    print("-" * 100)
    print(
        f"answerable cases {summary['answerableCases']:>3}   hit {summary['hitRate']:.3f}   recall {summary['recall']:.3f}   "
        f"MRR {summary['mrr']:.3f}   nDCG {summary['ndcg']:.3f}   duplicate rate {summary['duplicateRate']:.3f}"
    )
    print(
        f"no-answer cases  {summary['noAnswerCases']:>3}   correctly returned nothing {summary['correctAbstentionRate']:.3f}   "
        f"avg results when there was no answer {summary['avgResultsWhenNoAnswer']}"
    )
    for kind, entry in summary["byKind"].items():
        if "hitRate" in entry:
            print(f"   {kind:<11} n={entry['cases']:<3} hit {entry['hitRate']:.3f}  recall {entry['recall']:.3f}  MRR {entry['mrr']:.3f}  nDCG {entry['ndcg']:.3f}")
        else:
            print(f"   {kind:<11} n={entry['cases']:<3} correctly returned nothing {entry['correctAbstentionRate']:.3f}")
    misses = [c for c in report["cases"] if c["answerable"] and not c["hit"]]
    wrong = [c for c in report["cases"] if not c["answerable"] and not c["abstained"]]
    if misses:
        print("\nmissed (relevant post not in the top results):")
        for c in misses:
            print(f"   {c['id']:<24} got {c['returned']} result(s): {c['results'][:2]}")
    if wrong:
        print("\nreturned results although nothing should match:")
        for c in wrong:
            print(f"   {c['id']:<24} {c['returned']} result(s), first: {c['results'][:1]}")
    latencies = sorted(t["latencyMs"] for t in report["timings"])
    if latencies:
        print(f"\nlatency per query: median {latencies[len(latencies) // 2]} ms, p95 {latencies[int(len(latencies) * 0.95) - 1]} ms")


async def cmd_run(args: argparse.Namespace) -> int:
    warnings.filterwarnings("ignore")
    golden = load_golden(args.golden)
    cases = [case for case in golden["cases"] if not args.only or args.only in case["id"]]
    if not cases:
        print("No cases matched.", file=sys.stderr)
        return 1
    config = configure(args)
    missing = missing_labelled_titles(cases)
    if missing:
        print(f"WARNING: {len(missing)} labelled post(s) are not in collection {config['collection']}; those cases will count as misses:")
        for entry in missing:
            print(f"   {entry}")
    outcomes, timings = await run_cases(cases, args.top_k, translate=args.translate)
    report = {
        "label": args.label,
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "goldenSet": golden["meta"]["name"],
        "labelStatus": golden["meta"]["labelStatus"],
        "config": config,
        "summary": aggregate(outcomes),
        "missingLabelled": missing,
        "cases": [o.to_dict() for o in outcomes],
        "timings": timings,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{args.label}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(report)
    print(f"\nwrote {out_path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    after = json.loads(Path(args.after).read_text(encoding="utf-8"))
    print(f"{before['label']}  ->  {after['label']}")
    rows = [
        ("hit rate", "hitRate"), ("recall", "recall"), ("MRR", "mrr"), ("nDCG", "ndcg"),
        ("duplicate rate", "duplicateRate"), ("correct abstention", "correctAbstentionRate"),
    ]
    for label, key in rows:
        b, a = before["summary"][key], after["summary"][key]
        print(f"  {label:<20} {b:>7.3f} -> {a:>7.3f}   {a - b:+.3f}")
    before_cases = {c["id"]: c for c in before["cases"]}
    changed = []
    for case in after["cases"]:
        old = before_cases.get(case["id"])
        if old and (old["hit"] != case["hit"] or old["abstained"] != case["abstained"]):
            changed.append((case["id"], old, case))
    if changed:
        print("\ncases whose outcome changed:")
        for case_id, old, new in changed:
            if new["answerable"]:
                print(f"   {case_id:<24} hit {old['hit']:.0f} -> {new['hit']:.0f}")
            else:
                print(f"   {case_id:<24} abstained {old['abstained']} -> {new['abstained']}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from evals.retrieval.gate import evaluate, render

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8-sig"))
    failures = evaluate(report, thresholds)
    text = render(report, failures)
    print(text)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "compare":
        return cmd_compare(args)
    if args.command == "check":
        return cmd_check(args)
    return asyncio.run(cmd_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
