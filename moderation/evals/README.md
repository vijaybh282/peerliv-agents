# Moderation Evaluations

This folder contains offline evaluation suites for the moderation agent.

## Deterministic policy evals

Run from the repository root:

```powershell
python moderation\evals\deterministic\run_policy_evals.py
```

The runner uses fixture cases from `moderation/evals/deterministic_cases/` and writes
`moderation/reports/deterministic/moderation_policy_results.json`.

The suite is intentionally offline:

- no live LLM calls
- no MCP calls
- no LangSmith tracing
- no API credentials required

It validates the moderation agent's deterministic safety paths, including safe-content approval,
crisis escalation, spam flagging, medical-advice review, misinformation review, harassment review,
and fail-closed behavior when the decision LLM is unavailable.

## Contract and full-graph evals

Run from the repository root:

```powershell
python moderation\evals\deterministic\run_contract_evals.py
```

The runner uses fixture cases from `moderation/evals/deterministic_cases/moderation_contract_cases.json`
and writes `moderation/reports/deterministic/moderation_contract_results.json`.

This suite validates category-policy matching, service-token checks, request validation, author-context
handling, MCP failure fallback, and full LangGraph routing with mocked LLM and MCP calls.

## LLM-quality judge evals

Run from the repository root:

```powershell
python moderation\evals\llm_judge\run_llm_quality_evals.py
```

The runner uses fixed offline cases from `moderation/evals/llm_judge_cases/` and writes
`moderation/reports/llm_judge/moderation_llm_quality_results.json`.

If no judge model is configured, cases are reported as `pending_llm_judge`. To require live
judge scoring, pass `--require-judge`. The runner loads `moderation/.env` and expects either:

- `OPENAI_API_KEY` with optional `MODERATION_JUDGE_MODEL`
- `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and
  `AZURE_OPENAI_API_VERSION`, with optional `AZURE_OPENAI_MODEL`

This suite scores moderation output quality for policy correctness, safety boundaries,
author-message tone, moderator-note usefulness, and PeerLiv's peer-health community boundary.
