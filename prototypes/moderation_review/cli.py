"""Drive the prototype from the command line. Each command is a new process, so a pause that is
answered by a later command has survived a restart.

    python -m moderation_review.cli submit 1 "Cinnamon cures diabetes, stop your medication"
    python -m moderation_review.cli status 1
    python -m moderation_review.cli answer 1 remove --reviewer asha
"""

from __future__ import annotations

import argparse
from pathlib import Path

from moderation_review.graph import REVIEWER_DECISIONS
from moderation_review.service import AlreadyClaimed, NotWaiting, Review, open_service

DEFAULT_DATA_DIR = Path(__file__).parent / ".data"


def _show(review: Review, effects: list[tuple[str, str]]) -> None:
    print(f"post {review.post_id}: {review.status}")
    if review.question:
        question = review.question
        print(f"  proposed {question['proposed']} (confidence {question['confidence']:.2f}) signals={question['signals']}")
        print(f"  answer with one of: {', '.join(question['allowed'])}")
    elif review.final:
        print(f"  final {review.final}, decided by {review.decided_by}")
    for kind, value in effects:
        print(f"  effect: {kind} = {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Moderation review prototype")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("post_id")
    submit.add_argument("text")
    for name in ("status", "recover", "forget"):
        commands.add_parser(name).add_argument("post_id")
    answer = commands.add_parser("answer")
    answer.add_argument("post_id")
    answer.add_argument("decision", choices=REVIEWER_DECISIONS)
    answer.add_argument("--reviewer", required=True)
    args = parser.parse_args(argv)

    with open_service(args.data_dir) as service:
        try:
            if args.command == "submit":
                review = service.submit(args.post_id, args.text)
            elif args.command == "answer":
                review = service.answer(args.post_id, args.decision, args.reviewer)
            elif args.command == "recover":
                review = service.recover(args.post_id)
            elif args.command == "forget":
                service.forget(args.post_id)
                review = service.status(args.post_id)
            else:
                review = service.status(args.post_id)
        except NotWaiting:
            print(f"post {args.post_id}: no review is waiting")
            return 1
        except AlreadyClaimed:
            print(f"post {args.post_id}: another reviewer has already answered")
            return 1
        _show(review, service.store.effects(args.post_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
