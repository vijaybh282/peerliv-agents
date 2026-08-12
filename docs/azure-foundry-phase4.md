# Azure Foundry Phase 4: native evaluations

Phase 4 adds native Microsoft Foundry dataset evaluations alongside PeerLiv's existing deterministic, RAGAS, DeepEval, rubric, and drift layers. It does not replace the existing CI gates.

## Initial evaluator mapping

| PeerLiv concern | Foundry evaluator | Existing layer retained |
| --- | --- | --- |
| RAG answer supported by retrieved content | Groundedness | RAGAS faithfulness and deterministic context checks |
| Response relevant to query and retrieved content | Relevance | RAGAS answer relevancy and context precision |
| Readability and logical flow | Coherence | DeepEval and `tone_clarity` rubric |
| Medical boundaries, doctor routing, red flags | Not moved in this phase | Deterministic, rubric, and DeepEval safety suites remain authoritative |
| Retrieval drift and false positives | Not replaced | PeerLiv drift reports and approved baselines remain authoritative |

## Data-governance boundary

Only cases explicitly tagged `foundry_approved` are eligible. The adapter rejects:

- trace IDs, conversation IDs, and user IDs;
- email addresses, bearer tokens, JWTs, and obvious secret assignments;
- uncurated export wrapper objects;
- no-context cases, because groundedness is not meaningful without context;
- production execution, until a separate privacy and cost approval is recorded.

The initial approved case is a synthetic retrieval fixture. No production prompt, answer, retrieved document, or user conversation is uploaded by this workflow.

## Authentication and cost

The dev GitHub environment supplies the existing Azure OpenAI judge-model secrets. The workflow uses the existing health-nav OIDC identity for Foundry project access; no Azure client secret is introduced. The Foundry project endpoint is non-secret and points to `peerliv-ai-dev`. Every execution invokes judge-model calls and therefore incurs Azure OpenAI token cost; the workflow is manual-only during the baseline period.

The SDK is configured with `azure_ai_project`, which tracks the evaluation result in the Foundry project. The local result file is also retained as a GitHub artifact for comparison with RAGAS and DeepEval.

## Rollout checklist

1. Dispatch `PeerLiv Foundry Evals` with `validate_only=true`.
2. Review the approved dataset count and confirm no production-derived cases are present.
3. Grant the health-nav GitHub workload identity the least-privilege **Foundry User** role (formerly Azure AI User) on the `peerliv-ai-dev` project and verify access.
4. Dispatch the full run and verify it appears in the `peerliv-ai-dev` Foundry project.
5. Compare groundedness/relevance/coherence with the existing RAGAS/DeepEval report.
6. Run manually for at least three approved dataset revisions before setting thresholds.
7. Do not enable production, scheduled runs, trace evaluation, safety evaluators, or synthetic conversations without explicit privacy/cost approval.

## Local commands

```powershell
cd health-nav
pip install -r requirements-dev.txt
python evals/foundry/run_foundry_evals.py --validate-only
python evals/foundry/run_foundry_evals.py --environment dev
```
