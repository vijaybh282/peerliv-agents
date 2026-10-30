from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
from app.prototypes.semantic_posts.rebuild import abandon_rebuild, finish_rebuild, new_versioned_name
from app.prototypes.semantic_posts.service import index_posts
from app.prototypes.semantic_posts.target import confirmed, format_target
from app.config import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill eligible PeerLiv posts from SQL into the Qdrant semantic index."
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional total max; 0 indexes all eligible posts.")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--community-id", default=None)
    parser.add_argument(
        "--api-base",
        default=None,
        help="Override PEERLIV_API_BASE for this run, for example http://localhost:5169.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help=(
            "Rebuild the whole index. Builds a new collection and swaps the alias to it when done, "
            "so search is never left with an empty or half-built index. Needs no --limit or "
            "--community-id."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Do not ask for confirmation before writing (for unattended runs). The target is still printed.",
    )
    return parser.parse_args()


def _numeric(post_id: str) -> int:
    try:
        return int(post_id)
    except (TypeError, ValueError):
        return 0


async def main() -> None:
    args = parse_args()
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")

    base = settings.qdrant_posts_collection
    full_rebuild = args.recreate and not args.community_id and args.limit <= 0 and not args.dry_run
    if args.recreate and not full_rebuild and not args.dry_run:
        print("--recreate rebuilds the whole index, so it cannot be combined with --limit or --community-id.", file=sys.stderr)
        raise SystemExit(2)
    target = new_versioned_name(base) if full_rebuild else base

    # Show what this run reads from and writes to before anything happens. A setting that was not exported
    # falls back to the local .env, so a run meant for production can otherwise quietly use dev values.
    print(format_target(), file=sys.stderr)
    if full_rebuild:
        print(f"  {'will build'.ljust(41)}  {target}, then point '{base}' at it", file=sys.stderr)
    if not args.dry_run and not confirmed(assume_yes=args.yes, interactive=sys.stdin.isatty()):
        print(
            "Nothing was written. Check the target above; run again and type 'yes' to continue, or pass --yes.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    trace_id = f"qdrant-index-{uuid.uuid4().hex[:8]}"
    total_indexed = 0
    total_fetched = 0
    total_skipped = 0
    total_failed = 0
    batches = 0
    samples = []
    swap = None
    try:
        after_post_id = 0
        recreate_next_batch = full_rebuild
        while True:
            remaining = args.limit - total_fetched if args.limit > 0 else args.batch_size
            if args.limit > 0 and remaining <= 0:
                break
            batch_limit = min(args.batch_size, remaining) if args.limit > 0 else args.batch_size
            posts = await fetch_indexable_posts(
                limit=batch_limit,
                after_post_id=after_post_id,
                community_id=args.community_id,
                trace_id=trace_id,
            )
            if not posts:
                break

            total_fetched += len(posts)
            samples.extend(post.payload for post in posts[: max(0, 3 - len(samples))])
            if not args.dry_run:
                try:
                    result = index_posts(posts, recreate_collection=recreate_next_batch, collection_name=target)
                    total_indexed += int(result.get("indexed", 0))
                    total_skipped += int(result.get("skipped", 0))
                    recreate_next_batch = False
                except Exception:
                    total_failed += len(posts)
                    raise
            batches += 1
            last_id = max(_numeric(post.post_id) for post in posts)

            if len(posts) < batch_limit or last_id <= after_post_id:
                break
            after_post_id = last_id

        if full_rebuild:
            if total_indexed == 0:
                print("No posts were indexed; the live index was left unchanged.", file=sys.stderr)
                abandon_rebuild(target)
                raise SystemExit(3)
            swap = finish_rebuild(base, target)
    except RuntimeError as exc:
        if full_rebuild:
            abandon_rebuild(target)
        print(f"Index export failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except Exception:
        if full_rebuild:
            abandon_rebuild(target)
        raise

    if args.dry_run:
        print(
            json.dumps(
                {
                    "traceId": trace_id,
                    "fetched": total_fetched,
                    "batches": batches,
                    "skipped": 0,
                    "failed": 0,
                    "sample": samples,
                },
                indent=2,
            )
        )
        return

    summary = {
        "traceId": trace_id,
        "collection": base,
        "fetched": total_fetched,
        "indexed": total_indexed,
        "skipped": total_skipped,
        "failed": total_failed,
        "batches": batches,
    }
    if swap:
        summary["builtCollection"] = target
        summary["previousCollection"] = swap["previous"]
        summary["prunedCollections"] = swap["pruned"]
        summary["replacedPlainCollection"] = swap["replacedPlainCollection"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
