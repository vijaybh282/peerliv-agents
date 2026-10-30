"""Author, review and index trusted knowledge chunks.

Workflow: validate -> import (drafts) -> list -> review (approve) -> index.
See scripts/README.md for the file format and the rules a chunk must pass.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.prototypes.trusted_knowledge import importer  # noqa: E402
from app.prototypes.trusted_knowledge.importer import ApiError  # noqa: E402

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_API = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Author, review and index trusted knowledge chunks.")
    parser.add_argument(
        "--api-base",
        default=None,
        help="Override PEERLIV_API_BASE for this run, for example https://localhost:7025.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    template = sub.add_parser("template", help="Write an empty CSV with the right columns.")
    template.add_argument("output", nargs="?", help="File to write. Prints to the screen when omitted.")

    validate = sub.add_parser("validate", help="Check a file without contacting the API.")
    validate.add_argument("file")

    imp = sub.add_parser("import", help="Validate a file and store its chunks as drafts.")
    imp.add_argument("file")
    imp.add_argument("--dry-run", action="store_true", help="Show what would happen; store nothing.")

    lst = sub.add_parser("list", help="List chunks by status so reviewers can read them.")
    lst.add_argument("--status", default="draft", choices=["draft", "approved", "rejected", "deprecated", "all"])
    lst.add_argument("--full", action="store_true", help="Print the full chunk text.")

    review = sub.add_parser(
        "review",
        help="Approve (or renew), reject or deprecate one chunk. Approving an approved chunk resets its re-review date.",
    )
    review.add_argument("knowledge_id")
    review.add_argument("--decision", required=True, choices=list(importer.REVIEW_DECISIONS))
    review.add_argument("--reviewer", required=True, help="Name or email of the person deciding.")
    review.add_argument("--refresh-days", type=int, default=None, help="Approve only: days until re-review (30-365, default 180).")
    review.add_argument("--notes", default=None)

    index = sub.add_parser("index", help="Rebuild the Qdrant trusted knowledge collection from approved chunks.")
    index.add_argument("--dry-run", action="store_true", help="Fetch and check; do not touch Qdrant.")
    return parser


# ── helpers ──────────────────────────────────────────────────────────────────────────────


def _out(text: str = "") -> None:
    print(text)


def _print_validation(report: importer.ValidationReport) -> None:
    for error in report.file_errors:
        _out(f"FILE   {error}")
    for row in report.rows:
        if row.errors:
            _out(f"row {row.number:>3}  {row.knowledge_id or '<no id>'}: {', '.join(row.errors)}")
    valid = len(report.items)
    _out(f"{len(report.rows)} row(s): {valid} valid, {report.error_count} with errors.")


def _flatten(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# ── commands ─────────────────────────────────────────────────────────────────────────────


def cmd_template(args: argparse.Namespace) -> int:
    if args.output:
        with open(args.output, "w", encoding="utf-8-sig", newline="") as handle:
            csv.writer(handle).writerow(importer.COLUMNS)
        _out(f"Wrote {args.output}")
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerow(importer.COLUMNS)
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    report = importer.validate_file(args.file)
    _print_validation(report)
    return EXIT_OK if report.ok else EXIT_INVALID


async def cmd_import(args: argparse.Namespace) -> int:
    report = importer.validate_file(args.file)
    _print_validation(report)
    if not report.ok:
        _out("Nothing was sent. Fix the rows above and run again.")
        return EXIT_INVALID

    async with importer.make_client(args.api_base) as client:
        result = await importer.import_chunks(client, report.items, dry_run=args.dry_run)

    prefix = "DRY RUN - nothing was saved. " if args.dry_run else ""
    _out(
        f"{prefix}created {result['created']}, updated {result['updated']}, "
        f"unchanged {result['unchanged']}, rejected {result['rejected']}."
    )
    for row in result["rows"]:
        if row.get("errors"):
            _out(f"  {row['knowledgeId']}: rejected - {', '.join(row['errors'])}")
        elif row.get("note"):
            _out(f"  {row['knowledgeId']}: {row['outcome']} - {row['note']}")
    if not args.dry_run and (result["created"] or result["updated"]):
        _out("Chunks are drafts. Review each one with: trusted_knowledge.py review <id> --decision approve --reviewer <you>")
    return EXIT_INVALID if result["rejected"] else EXIT_OK


async def cmd_list(args: argparse.Namespace) -> int:
    async with importer.make_client(args.api_base) as client:
        items = await importer.list_chunks(client, args.status)
    if not items:
        _out(f"No {args.status} chunks.")
        return EXIT_OK
    for item in items:
        flag = "  [PAST REFRESH DATE]" if item.get("isRefreshExpired") else ""
        _out(f"{item['knowledgeId']}  [{item['reviewStatus']}] {item['condition']} / {item['category']}{flag}")
        _out(f"    {item['title']}  (source: {item['sourceName']}, {item['sourceUrl']})")
        _out(f"    {item['chunkText'] if args.full else _flatten(item['chunkText'], 160)}")
    _out(f"{len(items)} chunk(s).")
    return EXIT_OK


async def cmd_review(args: argparse.Namespace) -> int:
    async with importer.make_client(args.api_base) as client:
        result = await importer.review_chunk(
            client,
            args.knowledge_id,
            args.decision,
            args.reviewer,
            refresh_in_days=args.refresh_days,
            notes=args.notes,
        )
    _out(f"{result['knowledgeId']}: {result['reviewStatus']}")
    if args.decision == "approve":
        _out(f"  reviewed {result['reviewedAtUtc']}, re-review due {result['refreshDueAtUtc']}")
        _out("  Run the index command to publish approved chunks to the assistant.")
    return EXIT_OK


async def cmd_index(args: argparse.Namespace) -> int:
    from app.prototypes.trusted_knowledge.internal_api import fetch_indexable_trusted_chunks
    from app.prototypes.trusted_knowledge.service import index_trusted_chunks, validate_trusted_chunks

    chunks = []
    offset = 0
    while True:
        page = await fetch_indexable_trusted_chunks(limit=500, offset=offset)
        chunks.extend(page)
        if len(page) < 500:
            break
        offset += len(page)

    if not chunks:
        _out("No approved, in-date chunks to index. The Qdrant collection was NOT touched.")
        return EXIT_OK

    rejected = validate_trusted_chunks(chunks)
    if rejected:
        _out(f"{len(rejected)} approved chunk(s) fail the indexer's rules. Nothing was indexed:")
        for knowledge_id, errors in rejected.items():
            _out(f"  {knowledge_id}: {', '.join(errors)}")
        return EXIT_INVALID

    by_category = Counter(chunk.category for chunk in chunks)
    _out(f"{len(chunks)} approved chunk(s): " + ", ".join(f"{name} {count}" for name, count in sorted(by_category.items())))
    if args.dry_run:
        _out("DRY RUN - Qdrant was not touched.")
        return EXIT_OK

    # Recreating keeps the collection an exact copy of what is approved, so deprecated and
    # edited chunks disappear. It is safe here because chunks is not empty.
    result = await asyncio.to_thread(index_trusted_chunks, chunks, recreate_collection=True)
    _out(f"Indexed {result['indexed']} chunk(s) into {result['collection']} (vector size {result['vectorSize']}).")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.api_base:
        settings.peerliv_api_base = args.api_base.rstrip("/")

    sync_commands = {"template": cmd_template, "validate": cmd_validate}
    async_commands = {"import": cmd_import, "list": cmd_list, "review": cmd_review, "index": cmd_index}

    try:
        if args.command in sync_commands:
            return sync_commands[args.command](args)
        return asyncio.run(async_commands[args.command](args))
    except ApiError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        for error in exc.errors:
            print(f"  {error}", file=sys.stderr)
        return EXIT_API
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        return EXIT_API


if __name__ == "__main__":
    raise SystemExit(main())
