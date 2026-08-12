# Azure Foundry Phase 5: Admin operations handoff

Phase 5 connects PeerLiv's Admin experience to the Azure observability and evaluation resources established in Phases 1-4. It does not expose Azure credentials or query telemetry from the browser.

## Implemented ownership model

| Capability | Operator surface |
| --- | --- |
| Service health, latency, failures, distributed traces, evaluation trends, alerts | Application Insights / Azure Monitor |
| Approved synthetic native evaluation runs | Microsoft Foundry |
| Benchmark curation, RAGAS, deterministic and rubric evaluation, failed-case review | PeerLiv Evaluation Workbench |
| Baseline approval and quality/safety/cost/latency regression remediation | PeerLiv Drift Monitor |
| PeerLiv case diagnostics and governed benchmark export | PeerLiv Diagnostics |
| Token spend, model allocation, budget status, unresolved pricing | PeerLiv Cost Monitor |

The website now provides a configuration-driven **Azure Operations** hub. It opens the correct development or production Azure views in a separate tab and keeps PeerLiv-specific governance workflows inside the Admin application.

## Deployment variables

Configure these non-secret GitHub Actions variables in the `peerliv-app` repository:

| Environment | Application Insights | Foundry |
| --- | --- | --- |
| Development | `DEV_AZURE_MONITOR_URL` | `DEV_AZURE_FOUNDRY_PROJECT_URL` |
| Production | `PROD_AZURE_MONITOR_URL` | `PROD_AZURE_FOUNDRY_PROJECT_URL` |

Use Azure Portal or Foundry portal HTTPS links scoped to the matching environment. Never place connection strings, API keys, access tokens, or signed query links in these variables.

## Access and privacy

- The Admin route remains protected by the existing Microsoft identity and admin guard.
- Azure performs its own authorization after an operator opens a platform link.
- Links use a new browser context with `noopener noreferrer`.
- No trace, prompt, response, context, user identifier, or evaluation payload is passed in a URL.
- Missing or invalid links render as unconfigured rather than navigating to an unsafe location.

## Rollout checklist

1. Set the two development URL variables and deploy the `develop` branch.
2. Confirm an admin can open `hc-api-dev` Application Insights and `peerliv-ai-dev` Foundry using least-privilege Azure roles.
3. Confirm a non-admin cannot access `/admin/ai-operations`.
4. Confirm Azure links contain no credentials or user/case identifiers.
5. Keep LangSmith during the comparison window and record any investigation that cannot be completed in Azure.
6. After seven days of parity, decide whether to retire only the duplicated PeerLiv trace listing. Keep evaluation, drift, cost, baseline, and remediation controls.
7. Configure production links only after the dev review passes; production Foundry evaluations remain disabled until separately approved.

## Rollback

Remove the four URL variables or revert the Phase 5 UI change. Removing a URL disables its outbound action without affecting evaluation, tracing, or request processing.
