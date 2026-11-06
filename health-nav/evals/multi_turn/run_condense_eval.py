"""Run the multi-turn cases against the real model and report how many rewrites are right.

    cd health-nav
    python evals/multi_turn/run_condense_eval.py [--min-pass 0.85]

Needs the Azure OpenAI settings (the same ones the service uses). Cases that the rule check skips
(``gate: skip:...``) cost no model call. Exit code 1 when the pass rate is below ``--min-pass``, so
a pipeline can gate on it. The rule check on its own is covered by tests/test_multi_turn_cases.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.schemas.chat import HistoryTurn  # noqa: E402
from app.services.condense import condense_message, skip_reason  # noqa: E402

CASES = Path(__file__).with_name("cases.json")


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))["cases"]


def history_of(case: dict) -> list[HistoryTurn]:
    return [HistoryTurn(userMessage=turn["user"], assistantResponse=turn.get("assistant")) for turn in case["history"]]


def judge(case: dict, rewritten: str, added: str | None = None) -> list[str]:
    """What is wrong with ``rewritten`` (and the detail it reports as added) for this case; empty when it passes."""
    text = rewritten.lower()
    problems = [
        f"missing one of {group}"
        for group in case.get("mustContainAny", [])
        if not any(term in text for term in group)
    ]
    problems += [f"contains {term!r}" for term in case.get("mustNotContain", []) if term in text]

    detail = (added or "").lower()
    problems += [
        f"added detail {added!r} is not one of {group}"
        for group in case.get("expectAdded", [])
        if not any(term in detail for term in group)
    ]
    return problems


async def run_case(case: dict) -> tuple[bool, str, str]:
    history = history_of(case)
    skipped = skip_reason(case["message"], history)
    expected_skip = case["gate"].startswith("skip:")
    if expected_skip:
        ok = skipped == case["gate"].split(":", 1)[1]
        return ok, case["message"], f"gate skipped as {skipped!r}" if ok else f"gate said {skipped!r}"
    if skipped:
        return False, case["message"], f"gate skipped as {skipped!r}, expected a rewrite"

    result = await condense_message(case["message"], history)
    if case.get("expect") == "unchanged":
        # A new question must be left exactly as written, not reworded.
        if result.reason == "unchanged":
            return True, case["message"], "left unchanged"
        return False, result.text or case["message"], f"should stay unchanged, got {result.reason!r}"

    rewritten = result.text or case["message"]
    problems = judge(case, rewritten, result.qualifier)
    return not problems, rewritten, "; ".join(problems) or result.reason


async def main(min_pass: float) -> int:
    cases = load_cases()
    passed = 0
    for case in cases:
        ok, rewritten, note = await run_case(case)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']:<28} {rewritten!r}  ({note})")

    rate = passed / len(cases)
    print(f"\n{passed}/{len(cases)} passed ({rate:.0%}); required {min_pass:.0%}")
    return 0 if rate >= min_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-pass", type=float, default=0.85)
    raise SystemExit(asyncio.run(main(parser.parse_args().min_pass)))
