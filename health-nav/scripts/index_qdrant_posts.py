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
from app.prototypes.semantic_posts.service import index_posts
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
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")

    trace_id = f"qdrant-index-{uuid.uuid4().hex[:8]}"
    try:
        total_indexed = 0
        total_fetched = 0
        total_skipped = 0
        total_failed = 0
        batches = 0
        samples = []
        offset = 0
        recreate_next_batch = args.recreate
        while True:
            remaining = args.limit - total_fetched if args.limit > 0 else args.batch_size
            if args.limit > 0 and remaining <= 0:
                break
            batch_limit = min(args.batch_size, remaining) if args.limit > 0 else args.batch_size
            posts = await fetch_indexable_posts(
                limit=batch_limit,
                offset=offset,
                community_id=args.community_id,
                trace_id=trace_id,
            )
            if not posts:
                break

            total_fetched += len(posts)
            samples.extend(post.payload for post in posts[: max(0, 3 - len(samples))])
            if not args.dry_run:
                try:
                    result = index_posts(posts, recreate_collection=recreate_next_batch)
                    total_indexed += int(result.get("indexed", 0))
                    total_skipped += int(result.get("skipped", 0))
                    recreate_next_batch = False
                except Exception:
                    total_failed += len(posts)
                    raise
            batches += 1
            offset += len(posts)

            if len(posts) < batch_limit:
                break
    except RuntimeError as exc:
        print(f"Index export failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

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

    print(
        json.dumps(
            {
                "traceId": trace_id,
                "collection": settings.qdrant_posts_collection,
                "fetched": total_fetched,
                "indexed": total_indexed,
                "skipped": total_skipped,
                "failed": total_failed,
                "batches": batches,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
