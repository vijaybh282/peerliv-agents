# peerliv-agents

Monorepo for PeerLiv Python agents.

## Structure

- `shared/`: shared configuration, tracing, client helpers, and schemas
- `health-nav/`: health navigation chat agent
- `moderation/`: moderation agent
- `engagement/`: proactive unanswered-post engagement agent
- `mcp-server/`: shared FastMCP tool layer used by agents
- `.github/workflows/`: path-filtered deployment workflows

## Local development

1. Copy each agent's `.env.example` to `.env`.
2. Install dependencies inside each agent directory.
3. Run services locally with Docker Compose:

```bash
docker-compose up --build
```

## Notes

- `shared/` is installed as an editable package from each agent via `-e ../shared`.
- Agents call shared .NET-facing tools through `mcp-server`; set each agent's `MCP_SERVICE_TOKEN` to the matching token configured in `mcp-server/.env`.
- Shared changes should trigger both agent deployment workflows.

## AI cost rollups

The legacy admin cost page has been retired. Daily rollups can still be stored in
the PeerLiv API table `agent_cost_daily` while cost reporting moves to Azure Cost
Management and Azure Monitor.

Required environment variables:

```bash
LANGSMITH_API_KEY=...
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
PEERLIV_API_BASE_URL=http://localhost:5169
PEERLIV_INTERNAL_API_KEY=...
```

The rollup script loads `./.env` and `./shared/.env` from the repo root. Existing
shell environment variables take precedence over `.env` values; clear stale values
before running if needed.

Install rollup dependencies from the repo root:

```bash
python -m pip install -r requirements.txt
```

Local run:

```bash
python scripts/run_langsmith_cost_rollup.py --from 2026-05-31 --to 2026-06-07
```

Dry run:

```bash
python scripts/run_langsmith_cost_rollup.py --from 2026-05-31 --to 2026-06-07 --dry-run
```

Optional agent filter:

```bash
python scripts/run_langsmith_cost_rollup.py --from 2026-05-31 --to 2026-06-07 --agent health-nav
```

Replace existing rollups for the same date range before inserting canonical
rows:

```bash
python scripts/run_langsmith_cost_rollup.py --from 2026-06-01 --to 2026-06-15 --replace
```

The rollup remains available for historical exports and backend reconciliation;
it is no longer exposed in the PeerLiv admin navigation.
