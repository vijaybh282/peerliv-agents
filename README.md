# peerliv-agents

Monorepo for PeerLiv Python agents.

## Structure

- `shared/`: shared configuration, tracing, client helpers, and schemas
- `health-nav/`: health navigation chat agent
- `moderation/`: moderation agent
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
- Shared changes should trigger both agent deployment workflows.
