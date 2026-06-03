# PeerLiv Agent Evals

Run the curated MVP eval suite from `src/ai-python`:

```powershell
python evals/run_agent_evals.py
```

The default `workflow` mode calls the LangGraph workflow directly. It uses the same Azure OpenAI and internal PeerLiv API configuration as the agent service, so local/dev environment variables must be present.

To test a running FastAPI agent service instead:

```powershell
python evals/run_agent_evals.py --mode endpoint --endpoint-url http://localhost:8000/agent/chat
```

Useful options:

- `--case <id>` runs one eval case.
- `--json-output eval-results.json` writes a machine-readable report.
- `--fail-fast` stops after the first failure.

Add new cases to `agent_eval_cases.json`. Supported checks include expected intent, crisis/blocked flags, required response substrings, forbidden response substrings, expected agent name, and expected workflow steps.

Cases can declare `"requires_services": ["azure_openai", "peerliv_internal_api"]`. In default workflow mode, those cases are skipped when `AZURE_OPENAI_ENDPOINT` or `PEERLIV_API_BASE` is not reachable. Use `--strict-services` when you want missing dependencies to fail the run, such as in CI or a fully started local stack.

## Retrieval / RAGAS Evals

RAGAS is used only for retrieval-oriented checks: `posts/search`, grounded search answers, search-result summaries, and weak/no-result retrieval benchmarks. It is intentionally not used for rewrite quality, community recommendation UX, crisis handling, or general routing.

Run static retrieval benchmark cases:

```powershell
python evals/run_retrieval_ragas.py
```

Run against the current LangGraph workflow:

```powershell
python evals/run_retrieval_ragas.py --mode workflow --retrieval-mode current_search
```

Run against a running FastAPI agent service:

```powershell
python evals/run_retrieval_ragas.py --mode endpoint --endpoint-url http://localhost:8000/agent/chat
```

Useful options:

- `--case <id>` runs one retrieval eval case.
- `--tag benchmark_candidate` runs future retrieval-improvement benchmark candidates.
- `--retrieval-mode current_search|improved_search|hybrid_retrieval` labels reports for comparison.
- `--metrics faithfulness,context_precision` selects RAGAS metrics.
- `--json-output retrieval-ragas-results.json` writes a comparison-friendly report.
- `--require-ragas` fails when RAGAS is not installed; otherwise deterministic retrieval checks still run.
- `--skip-ragas` runs deterministic retrieval checks only, useful when curating trace-derived datasets without eval LLM calls.

Retrieval cases live in `retrieval_ragas_cases.json`. Each case can include:

- `query`
- `contexts` for static benchmark replay
- `answer` for static grounded-answer scoring
- `reference` when useful for RAGAS metrics
- `retrieval_mode`, `category`, and `tags`
- `expected_context_terms_any`, `min_contexts`, and `expected_no_results`
- optional metric `thresholds`

To build a benchmark dataset from real search-miss and low-feedback traces, export from the ASP.NET admin diagnostics API:

```powershell
$env:PEERLIV_ADMIN_BEARER_TOKEN = "<admin-token>"
python evals/build_retrieval_benchmark_dataset.py --base-url https://localhost:7025 --allow-invalid-cert
```

The export writes `retrieval_benchmark_export.generated.json` by default. It preserves trace and feedback metadata for curation and includes a nested `ragasCase` for each benchmark item. The RAGAS runner can consume the export wrapper directly:

```powershell
python evals/run_retrieval_ragas.py --cases evals/retrieval_benchmark_export.generated.json --mode static --skip-ragas
```

Useful export filters:

- `--label no_result` exports only no-result search benchmarks.
- `--label weak_result` exports low-feedback or weak search cases.
- `--from-utc 2026-04-01T00:00:00Z` limits the source trace window.
- `--retrieval-mode current_search` labels the dataset for later comparison.

For future vector or hybrid retrieval, add cases or rerun the same cases with a new `--retrieval-mode` label and compare the JSON reports. No vector retrieval is required for the current integration.

## Admin AI Evaluation Workbench

The ASP.NET admin UI can import the same benchmark JSON exported from AI Diagnostics and call health-nav internal eval endpoints:

- `POST /internal/evals/retrieval/import-preview`
- `POST /internal/evals/retrieval/run-static`

Both endpoints require the normal `x-service-token` header when `SERVICE_TOKEN` is configured. The static run extracts `items[*].ragasCase`, plain case arrays, or `cases` arrays and evaluates only the saved query, answer, contexts, and reference. It does not call the live chatbot.

RAGAS runs only on with-context cases by default. No-result cases with empty contexts use deterministic checks because faithfulness and context precision are not meaningful without retrieved context. The default thresholds are:

- faithfulness >= 0.80
- context_precision >= 0.60
- answer_relevancy >= 0.70
