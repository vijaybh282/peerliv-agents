"""How often does each planner's first choice of workers match the labelled one?

    python -m health_supervisor.eval_routing
    python -m health_supervisor.eval_routing --model --env-file ../health-nav/.env --repeats 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from health_supervisor.cli import load_env
from health_supervisor.planners import Planner, azure_llm, model_planner, rule_planner

CASES = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))


def score(planner: Planner) -> tuple[int, list[str], float]:
    misses = []
    started = time.perf_counter()
    for case in CASES:
        chosen = planner(case["question"], [])
        if sorted(chosen) != sorted(case["workers"]):
            misses.append(f"{case['question'][:70]!r}: chose {chosen or 'none'}, expected {case['workers'] or 'none'}")
    per_case_ms = (time.perf_counter() - started) * 1000 / len(CASES)
    return len(CASES) - len(misses), misses, per_case_ms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--env-file")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    load_env(args.env_file)
    planners = [("rules", rule_planner)]
    if args.model:
        # No rule fallback here: a failed model call must show up as a failure, not as the rules' answer.
        def failed(question, results):
            return ["model_call_failed"]

        planners.append(("model", model_planner(azure_llm(), fallback=failed)))

    for name, planner in planners:
        for run in range(1, (args.repeats if name == "model" else 1) + 1):
            correct, misses, per_case_ms = score(planner)
            print(f"{name} run {run}: {correct}/{len(CASES)} correct, {per_case_ms:.0f} ms per choice")
            for miss in misses:
                print("   ", miss)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
