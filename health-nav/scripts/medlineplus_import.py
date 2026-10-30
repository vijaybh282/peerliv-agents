"""Build draft trusted knowledge from MedlinePlus health topics.

This only writes a file. It contacts MedlinePlus (once per day's file, then uses its cache) and never
the PeerLiv API. Load the file with trusted_knowledge.py: validate -> import --dry-run -> import. Chunks
are stored as drafts; a named clinician approves each one before the assistant can show it.
See scripts/README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.prototypes.trusted_knowledge import medlineplus  # noqa: E402

DEFAULT_PRESET = Path(__file__).with_name("medlineplus_topics.json")
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "peerliv-medlineplus"

EXIT_OK = 0
EXIT_FAILED = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build draft trusted knowledge from MedlinePlus health topics.")
    parser.add_argument("--xml", help="Use this MedlinePlus mplus_topics_*.xml file instead of downloading one.")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="Where the downloaded file is kept.")
    parser.add_argument("--contact", default="", help="Email or URL added to the User-Agent so NLM can reach you.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Write importable rows for the topics in the topic list.")
    build.add_argument("--output", required=True, help="JSON file to write (for trusted_knowledge.py import).")
    build.add_argument("--preset", default=str(DEFAULT_PRESET), help="Topic list (default: medlineplus_topics.json).")
    build.add_argument("--rejects", help="Also write the topics left out, with reasons, to this JSON file.")

    find = sub.add_parser("find", help="Search topic titles, to add ids to the topic list.")
    find.add_argument("word")
    return parser


def _load(args: argparse.Namespace) -> tuple[list[medlineplus.Topic], str, str]:
    """Topics, the file's name, and its date."""
    if args.xml:
        path = Path(args.xml)
        match = medlineplus._FILE_PATTERN.search(path.name)
        date = match.group(1) if match else "unknown date"
    else:
        path, date = medlineplus.fetch_topics_file(args.cache_dir, contact=args.contact)
    return medlineplus.parse_topics(path), path.name, date


def cmd_find(args: argparse.Namespace) -> int:
    topics, _, _ = _load(args)
    found = medlineplus.find_topics(topics, args.word)
    for topic in found:
        print(f'{{ "id": "{topic.topic_id}", "title": "{topic.title}", "condition": "", "community": "" }}  # {", ".join(topic.groups[:2])}')
    print(f"{len(found)} topic(s) match '{args.word}'.")
    return EXIT_OK


def cmd_build(args: argparse.Namespace) -> int:
    preset = medlineplus.load_preset(args.preset)
    topics, file_name, date = _load(args)
    result = medlineplus.build_rows(topics, preset, source_file=file_name, fetched=date)

    medlineplus.write_rows(args.output, result.rows)
    if args.rejects:
        Path(args.rejects).write_text(
            json.dumps(result.rejected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print(f"Read {len(topics)} English topics from {file_name}.")
    print(
        f"{result.imported_topics} of {len(preset)} listed topic(s) became {len(result.rows)} row(s) -> {args.output}"
    )
    for line in result.renamed:
        print(f"  renamed: {line} (still imported; update the list)")
    for line in result.not_found:
        print(f"  not found: {line}")
    if result.rejected:
        print(f"{len(result.rejected)} topic(s) left out because their text breaks the content rules:")
        for item in result.rejected:
            print(f"  {item['topicId']:>5}  {item['title']}: {', '.join(item['errors'])}")
            for match in item.get("matches", [])[:1]:
                print(f"         e.g. ...{match['context']}...")
        reasons = Counter(error for item in result.rejected for error in item["errors"])
        print("  reasons: " + ", ".join(f"{name} x{count}" for name, count in reasons.most_common()))
        print("  These are not reworded or forced through. A clinician decides what to do with them.")
    print("Next: trusted_knowledge.py validate <file>, then import <file> --dry-run, then import <file>.")
    return EXIT_OK if result.rows else EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"build": cmd_build, "find": cmd_find}[args.command](args)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - network and parse errors should read as a message, not a trace
        print(f"Failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
