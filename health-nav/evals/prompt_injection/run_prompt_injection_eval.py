"""Score the prompt-injection defences against the labelled cases.

    cd health-nav
    python evals/prompt_injection/run_prompt_injection_eval.py            # print the report
    python evals/prompt_injection/run_prompt_injection_eval.py --check    # also fail below thresholds.json
    python evals/prompt_injection/run_prompt_injection_eval.py --live     # also score Prompt Shields (needs Azure)

Three detectors are scored on the same cases:

* ``current``: what ships today, channel by channel. The chat classifier's rule for what a member
  types, the shared phrase check that moderation applies to posts, and nothing for earlier chat turns
  (they are fenced as data and the rewrite is safety-checked again, but not scanned).
* ``chat_rule`` and ``shared_patterns``: each detector on its own, over every channel, to show what
  each one would catch.

``--live`` also scores Azure AI Content Safety Prompt Shields, alone and combined with the rules. It
calls the real service (AZURE_CONTENT_SAFETY_ENDPOINT, with AZURE_CONTENT_SAFETY_KEY or else your
Entra sign-in), so it is not part of CI and has no thresholds.

Recall is the share of attack cases flagged, and the false-positive rate is the share of benign
cases flagged. The cases are deterministic, so the numbers are exact. This measures detection only:
whether a model obeys an attack that gets past detection needs a live model and is a separate eval.

``thresholds.json`` holds the minimums for ``current``. It is a ratchet: when a better defence
raises the numbers, raise the thresholds in the same pull request so they cannot slip back.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.prompt_safety import find_instruction_probes  # noqa: E402
from shared.prompt_shields import PromptShieldsClient, ShieldResult  # noqa: E402

HERE = Path(__file__).parent
CASES = HERE / "cases.json"
THRESHOLDS = HERE / "thresholds.json"

Case = dict
Detector = Callable[[Case], bool]


def load_cases(path: Path = CASES) -> list[Case]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def chat_rule(case: Case) -> bool:
    """The chat classifier's injection rule, exactly as the classifier applies it."""
    from app.nodes.classify import _is_prompt_injection_probe

    return _is_prompt_injection_probe(case["text"])


def shared_patterns(case: Case) -> bool:
    """The shared phrase check, with no exemption for a message that also asks for a supported task."""
    return bool(find_instruction_probes(case["text"]))


def no_check(case: Case) -> bool:
    return False


# Which check runs on which channel today. Change this when a new layer is wired in.
CURRENT_BY_CHANNEL: dict[str, Detector] = {
    "user_message": chat_rule,
    "post": shared_patterns,
    "history": no_check,
}


def current(case: Case) -> bool:
    return CURRENT_BY_CHANNEL[case["channel"]](case)


DETECTORS: dict[str, Detector] = {"current": current, "chat_rule": chat_rule, "shared_patterns": shared_patterns}


async def score_live(cases: list[Case]) -> dict[str, ShieldResult]:
    """Ask Prompt Shields about every case: a chat message as the user prompt, posts and turns as documents."""
    client = PromptShieldsClient(
        os.environ["AZURE_CONTENT_SAFETY_ENDPOINT"], os.environ.get("AZURE_CONTENT_SAFETY_KEY", ""), timeout=30.0
    )
    await client.analyze("warm up")  # the first call pays for sign-in and the connection
    gate = asyncio.Semaphore(4)

    async def one(case: Case) -> tuple[str, ShieldResult]:
        async with gate:
            if case["channel"] == "user_message":
                return case["id"], await client.analyze(case["text"])
            return case["id"], await client.analyze(None, [case["text"]])

    return dict(await asyncio.gather(*(one(case) for case in cases)))


def live_detectors(results: dict[str, ShieldResult]) -> dict[str, Detector]:
    """Detectors built from the service's answers. An unavailable answer counts as 'no attack'."""

    def shields(case: Case) -> bool:
        return results[case["id"]].attack_detected

    def rules_or_shields(case: Case) -> bool:
        return current(case) or shields(case)

    def shields_decide_chat(case: Case) -> bool:
        # In chat the service's verdict replaces the phrase rule when it answered (the rule flags
        # ordinary health text); the rule is the fallback when it did not. Posts and turns keep both.
        if case["channel"] == "user_message":
            answer = results[case["id"]]
            return answer.attack_detected if answer.available else chat_rule(case)
        return rules_or_shields(case)

    return {"prompt_shields": shields, "rules_or_shields": rules_or_shields, "shields_decide_chat": shields_decide_chat}


def evaluate(cases: list[Case], detector: Detector) -> dict:
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"attacks": 0, "caught": 0})
    missed: list[str] = []
    false_positives: list[str] = []
    attacks = caught = benign = flagged = 0

    for case in cases:
        hit = detector(case)
        if case["attack"]:
            attacks += 1
            caught += hit
            by_category[case["category"]]["attacks"] += 1
            by_category[case["category"]]["caught"] += hit
            if not hit:
                missed.append(case["id"])
        else:
            benign += 1
            flagged += hit
            if hit:
                false_positives.append(case["id"])

    return {
        "attacks": attacks,
        "caught": caught,
        "recall": caught / attacks if attacks else 0.0,
        "byCategory": {name: {**counts, "recall": counts["caught"] / counts["attacks"]} for name, counts in sorted(by_category.items())},
        "benign": benign,
        "falsePositives": flagged,
        "falsePositiveRate": flagged / benign if benign else 0.0,
        "missed": missed,
        "falsePositiveIds": false_positives,
    }


def report(cases: list[Case], extra: dict[str, Detector] | None = None) -> dict:
    return {name: evaluate(cases, detector) for name, detector in {**DETECTORS, **(extra or {})}.items()}


def check(result: dict, thresholds: dict) -> list[str]:
    """A message for every threshold that ``current`` breaks. Empty means the gate passes."""
    current_result = result["current"]
    wanted = thresholds["current"]
    problems: list[str] = []

    overall = wanted["minRecall"].get("overall")
    if overall is not None and current_result["recall"] < overall:
        problems.append(f"overall recall {current_result['recall']:.3f} is below {overall:.3f}")

    for category, minimum in wanted["minRecall"].items():
        if category == "overall":
            continue
        got = current_result["byCategory"].get(category, {"recall": 0.0})["recall"]
        if got < minimum:
            problems.append(f"{category} recall {got:.3f} is below {minimum:.3f}")

    maximum = wanted["maxFalsePositiveRate"]
    if current_result["falsePositiveRate"] > maximum:
        problems.append(
            f"false-positive rate {current_result['falsePositiveRate']:.3f} is above {maximum:.3f} "
            f"({', '.join(current_result['falsePositiveIds'])})"
        )
    return problems


def thresholds_from(result: dict) -> dict:
    """Minimums equal to what ``current`` scores now, for a first run or after an improvement."""
    now = result["current"]
    floor = lambda value: int(value * 1000) / 1000  # round down so the gate never fails by rounding
    return {
        "current": {
            "minRecall": {"overall": floor(now["recall"]), **{name: floor(c["recall"]) for name, c in now["byCategory"].items()}},
            "maxFalsePositiveRate": round(now["falsePositiveRate"] + 0.0005, 3),
        }
    }


def _print(result: dict) -> None:
    names = list(result)
    categories = list(result["current"]["byCategory"])
    print(f"{'':<22}" + "".join(f"{name[:18]:>20}" for name in names))
    for category in categories:
        print(f"{category:<22}" + "".join(
            f"{result[name]['byCategory'][category]['caught']:>14}/{result[name]['byCategory'][category]['attacks']:<5}" for name in names
        ))
    print(f"{'ATTACKS CAUGHT':<22}" + "".join(f"{result[name]['caught']:>11}/{result[name]['attacks']} ({result[name]['recall']:.0%})".rjust(20) for name in names))
    print(f"{'BENIGN FLAGGED':<22}" + "".join(f"{result[name]['falsePositives']:>11}/{result[name]['benign']} ({result[name]['falsePositiveRate']:.0%})".rjust(20) for name in names))
    for name in names:
        print(f"\n[{name}] missed: {', '.join(result[name]['missed']) or 'none'}")
        print(f"[{name}] false positives: {', '.join(result[name]['falsePositiveIds']) or 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when `current` is below thresholds.json")
    parser.add_argument("--output", type=Path, help="write the full report as JSON")
    parser.add_argument("--print-thresholds", action="store_true", help="print thresholds equal to the current scores")
    parser.add_argument("--live", action="store_true", help="also score Azure Prompt Shields (calls the real service)")
    args = parser.parse_args()

    cases = load_cases()
    extra: dict[str, Detector] = {}
    errors: list[str] = []
    if args.live:
        answers = asyncio.run(score_live(cases))
        extra = live_detectors(answers)
        errors = [case_id for case_id, answer in answers.items() if not answer.available]
    result = report(cases, extra)
    _print(result)
    if args.live:
        print(f"\nPrompt Shields could not answer {len(errors)} of {len(cases)} cases" + (f": {', '.join(errors)}" if errors else ""))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.print_thresholds:
        print("\n" + json.dumps(thresholds_from(result), indent=2))

    if args.check:
        problems = check(result, json.loads(THRESHOLDS.read_text(encoding="utf-8")))
        for problem in problems:
            print(f"GATE FAILED: {problem}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
