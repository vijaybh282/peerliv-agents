"""Ask the supervisor a question and see which workers it used.

    python -m health_supervisor.cli "What is PCOS and how do others cope with the fatigue?"
    python -m health_supervisor.cli --model --env-file ../health-nav/.env "..."
"""

from __future__ import annotations

import argparse

from health_supervisor.graph import ask, build_graph
from health_supervisor.planners import azure_llm, model_planner, rule_planner


def load_env(path: str | None) -> None:
    if path:
        from dotenv import load_dotenv

        load_dotenv(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Supervisor prototype")
    parser.add_argument("question")
    parser.add_argument("--model", action="store_true", help="let an Azure OpenAI model choose the workers")
    parser.add_argument("--env-file", help="file holding the AZURE_OPENAI_* settings")
    args = parser.parse_args(argv)

    load_env(args.env_file)
    planner = model_planner(azure_llm()) if args.model else rule_planner
    result = ask(build_graph(planner), args.question)
    print("path:", " -> ".join(result["trace"]))
    print()
    print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
