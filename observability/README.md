# PeerLiv Observability

## Purpose

Prometheus and Grafana provide real-time metrics and alerting for PeerLiv. This complements LangSmith traces and PeerLiv Admin dashboards.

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

- Prometheus/Grafana: real-time metrics, dashboards, alerts
- LangSmith: per-run LLM traces and debugging
- PeerLiv Admin: AI Diagnostics, Evaluation Workbench, Cost Monitor

## Azure Note

For Azure Container Apps:

- Prometheus should run inside the same Container Apps environment
- `/metrics` endpoints should be internal-only
- Prometheus should scrape internal FQDNs
- Grafana can be external only if protected

## Production Constraints

- Do not expose `/metrics` publicly in production.
- Do not put unbounded values in labels.
- Do not duplicate cost calculation logic.
- Cost metrics must eventually use the existing FinOps `cost_for` utility.
- PromQL belongs only in Grafana dashboard JSON files and Prometheus alert rule files.
