# Azure Foundry Phase 2: tracing and observability

Phase 2 adds privacy-first Azure Monitor/OpenTelemetry tracing to the four Python services while LangSmith remains enabled for comparison. Telemetry is opt-in and does not become a startup dependency when disabled.

## Implemented services

| Service | OpenTelemetry service name |
| --- | --- |
| Health navigation | `peerliv-health-nav` |
| Moderation | `peerliv-moderation` |
| Engagement | `peerliv-engagement` |
| MCP server | `peerliv-mcp-server` |

The shared initializer automatically instruments FastAPI, HTTPX, and LangChain. PeerLiv middleware adds only bounded route, environment, service, status, and error-category attributes. Prompts, responses, request bodies, query strings, headers, user identifiers, and retrieved documents are not added by PeerLiv instrumentation.

## Privacy and cost controls

- `AZURE_OBSERVABILITY_ENABLED=false` is the safe default.
- Content capture is disabled unless `PEERLIV_TRACE_CONTENT_ENABLED=true`.
- Production startup rejects content capture even if it is accidentally requested.
- Application log export is disabled in the Python initializer to avoid duplicating existing container logs and ingesting sensitive free text.
- Production sampling defaults to 5%; non-production defaults to 100%.
- Custom attributes must be present in `SAFE_ATTRIBUTE_KEYS` and all strings are redacted and limited to 256 characters.
- The connection string must be an Azure platform secret and must never be committed or logged.

## Dev-first rollout

Configure one development Container App at a time:

```text
APP_ENV=dev
AZURE_OBSERVABILITY_ENABLED=true
APPLICATIONINSIGHTS_CONNECTION_STRING=<hc-api-dev platform secret>
AZURE_AI_PROJECT_ENDPOINT=https://peerliv-ai-dev.services.ai.azure.com/api/projects/peerliv-ai-dev
OTEL_SERVICE_NAME=<service name from the table above>
PEERLIV_TRACE_SAMPLE_RATE=1.0
PEERLIV_TRACE_CONTENT_ENABLED=false
```

After deploying the new image, run the synthetic verification inside the service image:

```powershell
python scripts/verify_azure_observability.py --service peerliv-observability-verification
```

Verify in the development Application Insights Logs view:

```kusto
dependencies
| where timestamp > ago(30m)
| where name == "peerliv.synthetic.phase2"
| project timestamp, name, operation_Id, cloud_RoleName, customDimensions
```

Confirm that the fake email is absent, `cloud_RoleName` is the expected service, and no matching trace appears in production. Then exercise a representative request and compare its timing/status topology with LangSmith.

## Production rollout

Only after development verification succeeds, deploy the same code to production with:

```text
APP_ENV=prod
AZURE_OBSERVABILITY_ENABLED=true
APPLICATIONINSIGHTS_CONNECTION_STRING=<peerliv-api-prod platform secret>
AZURE_AI_PROJECT_ENDPOINT=https://peerliv-ai-prod.services.ai.azure.com/api/projects/peerliv-ai-prod
OTEL_SERVICE_NAME=<service name from the table above>
PEERLIV_TRACE_SAMPLE_RATE=0.05
PEERLIV_TRACE_CONTENT_ENABLED=false
```

Start with one production service, observe ingestion and failures for 24 hours, then enable the remaining services. Keep LangSmith tracing during the comparison period. Increase sampling only for a time-bounded incident and restore it afterward.

## Rollback

Set `AZURE_OBSERVABILITY_ENABLED=false` and create a new revision. This stops Azure trace initialization without changing request behavior. Keep the connection string as a platform secret so rollback does not require secret rotation.
