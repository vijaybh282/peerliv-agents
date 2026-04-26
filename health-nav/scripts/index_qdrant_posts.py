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
        description="Index a small subset of PeerLiv posts into Qdrant."
    )
    parser.add_argument("--limit", type=int, default=100)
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
        posts = await fetch_indexable_posts(
            limit=args.limit,
            community_id=args.community_id,
            trace_id=trace_id,
        )
    except RuntimeError as exc:
        print(f"Index export failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.dry_run:
        print(
            json.dumps(
                {
                    "traceId": trace_id,
                    "fetched": len(posts),
                    "sample": [post.payload for post in posts[:3]],
                },
                indent=2,
            )
        )
        return

    result = index_posts(posts, recreate_collection=args.recreate)
    print(json.dumps({"traceId": trace_id, **result}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
