from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.prototypes.semantic_posts.service import semantic_search_posts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query Qdrant semantic post search.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--community-id", default=None)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = semantic_search_posts(
        query=args.query,
        top_k=args.top_k,
        community_id=args.community_id,
    )

    if args.json:
        print(json.dumps({"items": [item.to_dict() for item in results]}, indent=2))
        return

    print(f"Semantic results for: {args.query}")
    if not results:
        print("No semantic results found.")
        return

    for index, item in enumerate(results, start=1):
        print(
            f"{index}. score={item.score:.4f} postId={item.post_id} "
            f"[{item.community_name}] {item.title}"
        )
        print(f"   {item.excerpt}")


if __name__ == "__main__":
    main()
