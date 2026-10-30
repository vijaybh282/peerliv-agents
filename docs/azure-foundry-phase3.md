# Azure Foundry Phase 3: evaluation operations

Phase 3 operationalizes PeerLiv evaluation and drift monitoring in Azure Monitor while keeping the PeerLiv Admin workbench for benchmark curation, manual runs, report inspection, and governance actions.

## Implemented telemetry

- Static workbench runs emit one aggregate run span and bounded score spans.
- CI, nightly, and drift workflows publish aggregate reports through `scripts/publish_eval_telemetry.py`.
- Telemetry includes suite, result, case counts, bounded metric name, score, and drift status only.
- Prompts, answers, contexts, queries, case IDs, trace IDs, evaluation IDs, and failure messages are never exported by the Phase 3 publisher.
- Publishing is non-blocking when Azure observability is disabled or the connection string is absent.

## GitHub environment configuration

Add `APPLICATIONINSIGHTS_CONNECTION_STRING` as an environment secret in both GitHub environments:

- `dev`: connection string for `hc-api-dev`
- `prod`/`main`: connection string for `peerliv-api-prod`

Do not create a repository-level shared value because that can mix development and production evaluation telemetry.

## Azure views and alerts

Use `observability/azure/phase3-evaluation-queries.kql` to create Workbook tiles for:

1. evaluation run pass/fail and case totals;
2. RAGAS/retrieval score trends;
3. drift status and critical metric counts.

Create the two scheduled-query alerts described in `observability/azure/phase3-alerts.json`. Attach an existing action group only after validating dev alert volume.

## Ownership split

- Azure Monitor/Application Insights: platform health, distributed traces, score trends, evaluation failures, drift alerts, and cross-service dashboards.
- Microsoft Foundry: AI trace/evaluation exploration where supported by the connected project.
- PeerLiv Admin: benchmark import/export, manual evaluation runs, failed-case review, baseline approval, and remediation workflows.
- LangSmith: retain during parity comparison; remove only after Azure views cover required trace investigations.

## Rollout

1. Add the dev GitHub environment secret and run the evaluation workflow manually.
2. Confirm `peerliv.evaluation.run`, `peerliv.evaluation.metric`, and `peerliv.evaluation.drift` in `hc-api-dev`.
3. Create the dev Workbook and alerts with notifications disabled, then validate for seven days.
4. Add the production environment secret and enable production publishing at the existing 5% trace sampling policy.
5. Enable alert notifications and review ingestion/cost after the first week.
