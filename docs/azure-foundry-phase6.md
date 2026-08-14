# Azure Foundry Phase 6: controlled observability cutover

Phase 6 adds a reversible provider policy and an aggregate parity gate. It does not remove LangSmith automatically. Phase 5 code was pushed on August 12, 2026, but elapsed time alone does not satisfy the comparison gate: an Azure-only production cutover requires seven complete, passing daily windows.

## Provider policy

Set `PEERLIV_OBSERVABILITY_MODE` independently in each deployed service:

| Mode | Azure Monitor | LangSmith | Intended use |
| --- | --- | --- | --- |
| unset | Existing provider flags remain authoritative | Existing provider flags remain authoritative | Backward compatibility |
| `dual` | Allowed when `AZURE_OBSERVABILITY_ENABLED=true` | Allowed when `LANGSMITH_TRACING=true` | Dev and time-bounded parity validation |
| `azure` | Allowed | Forced off | Post-approval target state |
| `langsmith` | Forced off | Allowed | Emergency rollback if Azure export is impaired |
| `disabled` | Forced off | Forced off | Local tests or emergency telemetry stop |

The mode is a deny gate, not a credential or enable switch. Provider-specific flags and credentials are still required. An invalid value fails fast rather than silently selecting a provider.

## Aggregate parity gate

The parity tool accepts provider summaries containing only:

- bounded service name;
- request count;
- error count;
- p95 latency;
- total tokens.

Trace arrays, run arrays, prompts, responses, contexts, user IDs, and trace IDs are rejected. Default tolerances are:

- request-count relative delta: 10%;
- error-rate absolute delta: 2 percentage points;
- p95-latency relative delta: 20%;
- token-total relative delta: 10%;
- minimum provider sample: 20 requests per service and window.

Export Azure aggregates using `observability/azure/phase6-parity-summary.kql`. Produce an equivalent aggregate from LangSmith root/runtime runs without exporting trace content, then run:

```powershell
python scripts/compare_observability_parity.py `
  --azure reports/parity/azure-2026-08-13.json `
  --langsmith reports/parity/langsmith-2026-08-13.json `
  --output reports/parity/parity-2026-08-13.json
```

Exit code `0` means every service passed. Exit code `2` means the cutover must remain blocked.

## Cutover conditions

All conditions are required before setting a production service to `azure`:

1. Seven complete daily parity reports pass for that service.
2. Azure contains the required failure, latency, token, and evaluation signals.
3. Privacy review confirms prompt/response content capture remains disabled.
4. Application Insights ingestion remains within the configured cost cap.
5. Azure Cost Management and Azure Monitor retain the required cost and token signals.

The current cost rollup reads LangSmith. Therefore, keep LangSmith enabled for the services used by the cost rollup even if trace investigation parity passes. Migrating cost attribution to Azure token spans or Azure Cost Management is a separate prerequisite; do not accept missing cost data as a cutover side effect.

## Rollout and rollback

1. Deploy `PEERLIV_OBSERVABILITY_MODE=dual` to development services only.
2. Produce and review one aggregate report per complete UTC day.
3. Investigate provider deltas without exporting raw trace content.
4. After seven passing windows, approve one development service for `azure` mode and observe it for 24 hours.
5. Repeat service by service; production requires a separate approval.
6. Roll back instantly with `dual` or `langsmith`; no code or secret rotation is required.

Do not delete LangSmith keys, projects, decorators, or cost-rollup code during Phase 6. Removal is a later cleanup after trace parity and cost-source migration are both complete.
