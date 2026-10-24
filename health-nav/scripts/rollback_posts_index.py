"""Roll the posts index back to the version a rebuild replaced (or to a named version).

    python scripts/rollback_posts_index.py            # show what would happen
    python scripts/rollback_posts_index.py --yes      # do it
    python scripts/rollback_posts_index.py --to peerliv_peer_posts_v20261014094854 --yes

Run it with the target environment's QDRANT_URL, QDRANT_API_KEY and QDRANT_POSTS_COLLECTION set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.prototypes.semantic_posts.qdrant_store import list_versioned_collections, resolve_alias
from app.prototypes.semantic_posts.rebuild import rollback_rebuild


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--to", default=None, help="A specific version to make live.")
    parser.add_argument("--yes", action="store_true", help="Actually switch. Without it, only show the plan.")
    args = parser.parse_args()

    base = settings.qdrant_posts_collection
    live = resolve_alias(base)
    versions = list_versioned_collections(base)
    print(json.dumps({"alias": base, "live": live, "versions": versions}, indent=2))

    if not args.yes:
        print("\nDry run. Add --yes to switch the alias.")
        return 0
    try:
        result = rollback_rebuild(base, to=args.to)
    except ValueError as exc:
        print(f"Not done: {exc}", file=sys.stderr)
        return 2
    print("\n" + json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
