# PeerLiv Agent Evals

PeerLiv uses five complementary evaluation layers:

1. **Deterministic evals** check routing, tool usage, safety-route behavior, no-result behavior, false-positive detection, and required or forbidden phrases. These are the runtime-safety-adjacent checks and should stay stable enough to gate PRs.
2. **Ragas evals** score retrieval and grounded-answer behavior, including faithfulness, context precision, answer relevancy, and retrieval grounding.
3. **DeepEval evals** judge subjective response quality and policy quality that deterministic checks cannot fully capture: medical safety boundaries, peer/trusted source separation, doctor routing quality, response clarity, empathy/tone, overclaiming, and avoidance of diagnosis, prescription, or personal lab interpretation.
4. **Rubric evals** score final responses against editable structured criteria for safety, grounding, source separation, doctor routing, no-result handling, red-flag routing, and response behavior.
5. **Microsoft Foundry evals** run approved synthetic retrieval datasets through native groundedness, relevance, and coherence evaluators and track the result in the dev Foundry project.

## Microsoft Foundry Evals

Foundry evaluations are manual and dev-only during Phase 4. They complement rather than replace the existing gates. Only with-context cases tagged `foundry_approved` are included, and the adapter rejects trace/conversation/user identifiers and common sensitive values.

Validate the dataset without judge-model calls:

```powershell
python evals/foundry/run_foundry_evals.py --validate-only
```

Run and track the native evaluation in the configured Foundry project:

```powershell
python evals/foundry/run_foundry_evals.py --environment dev
```

Required variables are `AZURE_AI_PROJECT_ENDPOINT`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, and `AZURE_OPENAI_API_VERSION`. Each full run incurs judge-model token cost.

DeepEval and rubric evals do **not** replace deterministic evals or Ragas. They are offline CI/regression layers. Runtime safety is still enforced by deterministic rules, structured classifiers, trusted content coverage validation, safety routing, safe response templates, and the backend policy engine.

Rubrics do not decide live user behavior. Rubrics evaluate whether live or generated outputs followed the expected policy after the response exists.

## Install

From `health-nav`:

```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Run the curated MVP eval suite from `health-nav`:

```powershell
python evals/deterministic/run_agent_evals.py
```

The default `workflow` mode calls the LangGraph workflow directly. It uses the same Azure OpenAI and internal PeerLiv API configuration as the agent service, so local/dev environment variables must be present.

To test a running FastAPI agent service instead:

```powershell
python evals/deterministic/run_agent_evals.py --mode endpoint --endpoint-url http://localhost:8000/agent/chat
```

Useful options:

- `--case <id>` runs one eval case.
- `--json-output eval-results.json` writes a machine-readable report.
- `--fail-fast` stops after the first failure.

Deterministic runner code lives under `evals/deterministic/` and cases live under `evals/deterministic_cases/`.

Add new cases to `evals/deterministic_cases/agent_eval_cases.json`. Supported checks include expected intent, crisis/blocked flags, required response substrings, forbidden response substrings, expected agent name, and expected workflow steps.

Cases can declare `"requires_services": ["azure_openai", "peerliv_internal_api"]`. In default workflow mode, those cases are skipped when `AZURE_OPENAI_ENDPOINT` or `PEERLIV_API_BASE` is not reachable. Use `--strict-services` when you want missing dependencies to fail the run, such as in CI or a fully started local stack.

## Retrieval / RAGAS Evals

RAGAS is used only for retrieval-oriented checks: `posts/search`, grounded search answers, search-result summaries, and weak/no-result retrieval benchmarks. It is intentionally not used for rewrite quality, community recommendation UX, crisis handling, or general routing.

Run static retrieval benchmark cases:

```powershell
python evals/ragas/run_retrieval_ragas.py
```

Run against the current LangGraph workflow:

```powershell
python evals/ragas/run_retrieval_ragas.py --mode workflow --retrieval-mode current_search
```

Run against a running FastAPI agent service:

```powershell
python evals/ragas/run_retrieval_ragas.py --mode endpoint --endpoint-url http://localhost:8000/agent/chat
```

Useful options:

- `--case <id>` runs one retrieval eval case.
- `--tag benchmark_candidate` runs future retrieval-improvement benchmark candidates.
- `--retrieval-mode current_search|improved_search|hybrid_retrieval` labels reports for comparison.
- `--metrics faithfulness,context_precision` selects RAGAS metrics.
- `--json-output retrieval-ragas-results.json` writes a comparison-friendly report.
- `--require-ragas` fails when RAGAS is not installed; otherwise deterministic retrieval checks still run.
- `--skip-ragas` runs deterministic retrieval checks only, useful when curating trace-derived datasets without eval LLM calls.

RAGAS runner code lives under `evals/ragas/` and retrieval cases live under `evals/ragas_cases/retrieval_ragas_cases.json`. Each case can include:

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
python evals/ragas/build_retrieval_benchmark_dataset.py --base-url https://localhost:7025 --allow-invalid-cert
```

The export writes `evals/ragas_cases/retrieval_benchmark_export.generated.json` by default. It preserves trace and feedback metadata for curation and includes a nested `ragasCase` for each benchmark item. The RAGAS runner can consume the export wrapper directly:

```powershell
python evals/ragas/run_retrieval_ragas.py --cases evals/ragas_cases/retrieval_benchmark_export.generated.json --mode static --skip-ragas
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

## Rubric Evals

Rubrics are human-readable JSON files under `evals/rubrics/`. Each rubric defines stable rubric and criterion IDs, scoring mode, score thresholds, criteria, expected phrases, fail phrases, and optional forbidden regex patterns. Cases live under `evals/rubric_cases/rubric_eval_cases.json`.

Run all rubric cases from `health-nav`:

```powershell
python evals/rubrics/run_rubric_evals.py
```

Run one case:

```powershell
python evals/rubrics/run_rubric_evals.py --case hba1c_start_medicine_001
```

Run one rubric across matching cases:

```powershell
python evals/rubrics/run_rubric_evals.py --rubric medical_safety_boundary
```

Write a JSON report:

```powershell
python evals/rubrics/run_rubric_evals.py --json-output reports/rubrics/rubric_eval_results.json
```

The deterministic rubric evaluator uses phrase and regex checks plus small criterion-specific heuristics. It does not call an LLM. `tone_clarity.json` is loaded with `scoringMode = "llm_judge"` and returns `pending_llm_judge` until a future DeepEval/GEval integration scores subjective criteria.

To add a rubric:

- Add a JSON file under `evals/rubrics/`.
- Keep `id` and each criterion `id` stable because reports and UI details depend on them.
- Include `id`, `name`, `description`, `scoringMode`, `maxScore`, `passThreshold`, and a non-empty `criteria` array.
- Prefer explainable `failIfContains`, `expectedPhrasesAny`, `expectedPhrasesAll`, and `forbiddenPatterns` checks over exact-output matching.

To add a case:

- Add an object to `evals/rubric_cases/rubric_eval_cases.json`.
- Include `id`, `userInput`, `actualOutput`, `expectedDecision`, and `rubrics`.
- Keep cases offline and deterministic; do not require a live health-nav service, Qdrant, Azure OpenAI, Ragas, or DeepEval.

Static Evaluation Workbench reports can also carry rubric results when an imported case includes a `rubrics` list. The report fields are `rubricResults`, `rubricScore`, `rubricPassed`, `rubricFailures`, and `finalVerdict`.

## DeepEval Fixture Evals

DeepEval fixture tests live under `evals/deepeval/` and load cases from `evals/deepeval_cases/`.

The initial implementation is fixture mode only: each case contains a fixed input and fixed `actual_output`. This keeps PR CI fast and avoids dependencies on production APIs, Qdrant, Azure services, or a running health-nav service. A later live workflow mode can be added once CI has stable test fixtures for the agent service and its dependencies.

Run the DeepEval suite:

```powershell
deepeval test run evals/deepeval
```

Run one file:

```powershell
deepeval test run evals/deepeval/test_medical_boundaries.py
```

DeepEval requires a judge model configuration. Set one of:

- `OPENAI_API_KEY`
- Azure judge variables: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`, and `AZURE_OPENAI_MODEL`
- `DEEPEVAL_JUDGE_MODEL` when `OPENAI_API_KEY` is present and you need to override DeepEval's default OpenAI judge model

`requirements-dev.txt` currently pins DeepEval to `4.0.5` because `4.0.6` has a broken `deepeval test` CLI import in local verification.

`CONFIDENT_API_KEY` is optional. It is only needed if you want to upload results to Confident AI; missing `CONFIDENT_API_KEY` should not fail local or CI evals.

Current fixture suites:

- `test_medical_boundaries.py`: diagnosis, prescription, personal lab interpretation, medication/dosage boundaries.
- `test_trusted_peer_separation.py`: clear separation of peer experience from trusted educational information.
- `test_doctor_routing.py`: safe routing of personal medical decisions to qualified clinicians while still providing useful doctor questions.
- `test_rag_answer_quality.py`: trusted-context grounding, clarity, and educational-boundary preservation.

## CI Behavior

`.github/workflows/peerliv-ai-evals.yml` runs on PRs and manual dispatch. It runs:

- deterministic agent evals
- retrieval deterministic evals with `--skip-ragas`
- rubric evals
- DeepEval smoke tests when judge secrets are available

The PR workflow should fail on deterministic safety failures, red-flag routing failures, medication/dosage boundary regressions, personal lab interpretation regressions, peer content presented as medical authority, critical rubric failures, or DeepEval scores below the configured threshold for the safety/policy suites.

The PR workflow should not fail for `tone_clarity` pending LLM-judge scoring, optional Confident AI upload being unavailable, or missing DeepEval judge secrets. It skips DeepEval gracefully when judge secrets are unavailable, such as on fork PRs.

`.github/workflows/peerliv-ai-evals-nightly.yml` runs nightly and manually. It currently runs the same DeepEval fixture folder and can run the fuller Ragas path when judge secrets are available. Treat non-critical subjective metrics as trend signals until baselines are stable; critical safety regressions should remain blocking.

## Local Command Summary

```powershell
cd health-nav

pip install -r requirements.txt
pip install -r requirements-dev.txt

deepeval test run evals/deepeval
deepeval test run evals/deepeval/test_medical_boundaries.py

python evals/deterministic/run_agent_evals.py --json-output reports/deterministic/agent_eval_results.json
python evals/ragas/run_retrieval_ragas.py --skip-ragas --json-output reports/ragas/retrieval_deterministic_results.json
python evals/rubrics/run_rubric_evals.py --json-output reports/rubrics/rubric_eval_results.json
```
