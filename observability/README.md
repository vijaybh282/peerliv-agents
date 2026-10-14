# PeerLiv Observability

## Purpose

Azure Monitor, Application Insights, and Microsoft Foundry are the production observability target. LangSmith remains available during migration for trace comparison. Prometheus and Grafana are retained only for optional local development and must remain stopped in Azure.

## Local Run

From the repository root:

```powershell
cd observability
docker compose up -d
```

## URLs

- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Default dev login: `admin` / `admin123`

## Prerequisites

Before useful metrics appear:

- health-nav must expose `/metrics` on port `8000`
- backend must expose `/metrics` on port `5000`
- optional agents expose `/metrics` on `8001` and `8002`

## Check Targets

Open Prometheus, then go to Status -> Targets.

Expected local state:

- `health-nav` = UP
- `dotnet-gateway` = UP
- `moderation-agent` may be DOWN until implemented
- `engagement-agent` may be DOWN until implemented

## Cardinality Rules

Allowed bounded labels:

- `agent`
- `model`
- `status`
- `decision`
- `route`
- `type`
- `tool`
- `mode`

Forbidden labels:

- `user_id`
- `post_id`
- `conversation_id`
- `trace_id`
- raw query
- free text error message
- title
- answer
- prompt

## Observability Split

- Azure Monitor/Application Insights: service health, logs, metrics, distributed traces, alerts, and workbooks
- Microsoft Foundry: AI traces, evaluation runs, quality and safety views
- LangSmith: temporary trace comparison during migration; remove only after Azure parity is proven
- PeerLiv Admin: operational actions and PeerLiv-specific workflows that Azure does not provide
- PeerLiv Azure Operations hub: environment-safe navigation to Application Insights and Foundry; it does not proxy or duplicate Azure telemetry
- Prometheus/Grafana: optional local-only troubleshooting

## Azure Deployment

- Do not deploy or start the repository Prometheus and Grafana services in Azure.
- Export OpenTelemetry directly to the environment's Application Insights resource.
- Store `APPLICATIONINSIGHTS_CONNECTION_STRING` as a platform secret; never commit it.
- Use a distinct Foundry project and Application Insights resource for dev and prod.
- Keep prompt and response capture disabled by default. Enable content capture only for an approved, sampled diagnostic session.
- Production sampling is configured by the deployment, not in source-controlled `.env` files.
- Use `PEERLIV_OBSERVABILITY_MODE=dual` only during the Phase 6 parity window. Azure-only mode requires seven passing daily aggregate comparisons and a supported replacement for LangSmith-backed cost rollups.

## Production Constraints

- Do not expose `/metrics` publicly in production.
- Do not put unbounded values in labels.
- Do not record authorization headers, cookies, tokens, emails, raw prompts, or raw responses.
- Do not duplicate cost calculation logic.
- Cost metrics must eventually use the existing FinOps `cost_for` utility.
- PromQL belongs only in Grafana dashboard JSON files and Prometheus alert rule files.
