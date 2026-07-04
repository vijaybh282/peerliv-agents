# Engagement Evaluations

This folder contains offline evaluation suites for the engagement agent.

## Deterministic contract evals

Run from the repository root:

```powershell
engagement\.venv\Scripts\python.exe engagement\evals\deterministic\run_contract_evals.py
```

The runner uses fixture cases from `engagement/evals/deterministic_cases/` and writes
`engagement/reports/deterministic/engagement_contract_results.json`.

The suite is intentionally offline:

- no live Azure AI Search calls
- no live LLM calls
- no live MCP calls
- no live PeerLiv API calls
- no LangSmith tracing

It validates the engagement agent's deterministic contracts around candidate cooldown filtering,
notification-copy parsing and fallback behavior, backend send-result handling, and per-post workflow
skip accounting.

## LLM-quality judge evals

Run from the repository root:

```powershell
engagement\.venv\Scripts\python.exe engagement\evals\llm_judge\run_notification_quality_evals.py --require-judge
```

The runner uses fixed offline cases from `engagement/evals/llm_judge_cases/` and writes
`engagement/reports/llm_judge/engagement_notification_quality_results.json`.

If no judge model is configured, cases are reported as `pending_llm_judge`. The runner loads
`engagement/.env` and expects either:

- `OPENAI_API_KEY` with optional `ENGAGEMENT_JUDGE_MODEL`
- `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and
  `AZURE_OPENAI_API_VERSION`, with optional `AZURE_OPENAI_MODEL`

This suite scores notification copy for post specificity, recipient relevance, warm peer tone,
PeerLiv's peer-health boundary, and email-template fit.
