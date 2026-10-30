# Azure Foundry Phase 1 foundation

Phase 1 establishes isolated Azure resources and configuration contracts. It does not enable AI trace export in application code; that belongs to Phase 2 after redaction and sampling tests pass.

## Environment map

| Environment | Foundry project | Application Insights | Log Analytics workspace | Region |
| --- | --- | --- | --- | --- |
| Development | `peerliv-ai-dev` | `hc-api-dev` | `peerliv-logs` | East US / Central India |
| Production | `peerliv-ai-prod` | `peerliv-api-prod` | `workspace-hcprodrgADTk` | Central India |

Both workspaces have a 0.1 GB/day ingestion cap. Treat the cap as a cost safety net, not a retention or availability guarantee: telemetry can stop after the cap is reached.

## Deployment configuration contract

Set these values in Azure Container Apps or App Service configuration. Do not put secrets in source control.

| Setting | Development | Production | Notes |
| --- | --- | --- | --- |
| `AZURE_OBSERVABILITY_ENABLED` | `false` initially | `false` initially | Phase 2 turns this on service by service. |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | Secret from `hc-api-dev` | Secret from `peerliv-api-prod` | Platform secret; never log or commit. |
| `AZURE_AI_PROJECT_ENDPOINT` | `https://peerliv-ai-dev.services.ai.azure.com/api/projects/peerliv-ai-dev` | `https://peerliv-ai-prod.services.ai.azure.com/api/projects/peerliv-ai-prod` | Endpoint is not a credential. |
| `OTEL_SERVICE_NAME` | Stable service-specific name | Stable service-specific name | Use the names in each `.env.example`. |
| `PEERLIV_TRACE_SAMPLE_RATE` | `1.0` for controlled testing | Start at `0.05` | Increase only for a time-bounded investigation. |
| `PEERLIV_TRACE_CONTENT_ENABLED` | `false` | `false` | Requires explicit privacy review before enabling. |

The .NET website already exports to Azure Monitor when `APPLICATIONINSIGHTS_CONNECTION_STRING` is present. Keep the value in App Service configuration and use a slot-specific value so dev and prod telemetry cannot mix.

## Privacy and access baseline

- Record request identifiers, timing, model/deployment name, token counts, status, evaluation scores, and bounded error categories.
- Do not record authorization headers, cookies, secrets, email addresses, full user profiles, raw retrieved documents, raw prompts, or raw model responses.
- Keep trace content capture disabled by default.
- Grant trace readers the minimum required `Log Analytics Reader` access and review membership quarterly.
- Prefer managed identity for Azure service access. API keys and connection strings must be stored as Azure platform secrets and rotated if exposed.

## Phase 2 readiness checklist

- [ ] Add OpenTelemetry/Azure Monitor export to each Python service behind `AZURE_OBSERVABILITY_ENABLED`.
- [ ] Add PeerLiv span attributes and central redaction before export.
- [ ] Configure parent-based sampling and separate dev/prod service names.
- [ ] Send a synthetic trace that contains fake sensitive values and verify they are redacted.
- [ ] Verify a dev trace never appears in the production workspace and vice versa.
- [ ] Compare Azure and LangSmith traces for representative requests before changing the Admin UI.
- [ ] Add availability, failure-rate, latency, ingestion-cap, and evaluation-regression alerts.

## Cost controls

- No model deployment is part of Phase 1, so the Foundry project itself should not generate model-inference usage.
- Workspace daily caps are set to 0.1 GB/day in both environments.
- Keep prompt/response content capture off and avoid high-cardinality custom dimensions.
- Review ingestion by table after the first week of Phase 2 and set retention from measured usage.
