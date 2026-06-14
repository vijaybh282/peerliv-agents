from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.prototypes.semantic_posts.internal_api import fetch_indexable_posts
from app.prototypes.semantic_posts.service import sync_post_event


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply one SQL post outbox event to the Qdrant semantic index."
    )
    parser.add_argument("--event-type", required=True)
    parser.add_argument("--post-id", required=True)
    parser.add_argument(
        "--api-base",
        default=None,
        help="Override PEERLIV_API_BASE for this run, for example http://localhost:5169.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")

    if args.event_type in {"PostDeleted", "PostModerationStatusChanged"}:
        posts = await fetch_indexable_posts(limit=1, post_id=args.post_id)
        post = posts[0] if posts else None
        result = sync_post_event(args.event_type, post=post, post_id=args.post_id)
    else:
        posts = await fetch_indexable_posts(limit=1, post_id=args.post_id)
        post = posts[0] if posts else None
        if post is None:
            result = sync_post_event("PostDeleted", post_id=args.post_id)
        else:
            result = sync_post_event(args.event_type, post=post)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
