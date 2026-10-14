# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

A monorepo of three LLM-powered microservices for the PeerLiv health community platform:

- **`health-nav/`** — Real-time streaming chat agent for user navigation and support
- **`moderation/`** — Content moderation agent that classifies posts and produces structured decisions (approve/reject/escalate)
- **`engagement/`** — Scheduled proactive agent (runs every 6 hours) that matches unanswered posts to relevant members and queues email notifications
- **`shared/`** — Editable Python package installed into all three agents; contains base config, internal API clients, shared schemas, LLM factory, and tracing utilities

## Commands

Each agent is developed independently from its own directory.

**Install dependencies (run from agent directory):**
```bash
pip install -r requirements.txt  # includes -e ../shared for all agents
```

**Run locally (from agent directory):**
```bash
uvicorn app.main:app --reload --port 8000  # health-nav
uvicorn app.main:app --reload --port 8001  # moderation
uvicorn app.main:app --reload --port 8002  # engagement
```

**Run all services + Qdrant together:**
```bash
docker-compose up --build
```

**Trigger engagement agent manually:**
```bash
curl -X POST http://localhost:8002/v1/engagement/run
```

**Run tests:**
```bash
cd health-nav && python -m pytest tests/
```

## Architecture

### Shared Package (`shared/`)
The `shared/` package is installed as an editable dependency (`-e ../shared`) in all agents. Changes here affect all three agents and trigger all deployment workflows. It provides:
- `config_base.py` — `PeerLivBaseSettings` (Pydantic BaseSettings); each agent's `app/config.py` extends this
- `llm.py` — Azure OpenAI LLM factory
- `tracing.py` — LangSmith observability setup
- `internal_api/` — `httpx` async clients for PeerLiv backend APIs (posts, communities, member profiles, moderation)
- `schemas/` — Shared Pydantic models (`AuthorContext`, `Community`)

### Per-Agent Structure
Every agent follows the same layout:
```
app/
  main.py          # FastAPI entry point; /v1/health endpoint
  config.py        # Agent settings extending PeerLivBaseSettings
  graph/
    workflow.py    # LangGraph StateGraph definition (nodes + edges)
  nodes/           # Async node handler functions
  schemas/         # Pydantic state, request, and response models
  services/        # External integrations (APIs, LLM calls, observability)
  prompts/         # System prompts and PromptTemplate objects
```

### LangGraph Patterns
All agents use LangGraph `StateGraph` with a Pydantic model as state. Nodes are pure async functions:
```python
async def node_name(state: AgentState) -> dict:
    ...
    return {"field": updated_value}
```
Conditional routing uses `add_conditional_edges(source, route_fn, {key: node})`. Workflows are compiled with `graph.compile()` and invoked with `await workflow.ainvoke(state)`.

**health-nav** workflow: `safety_check → classify → handle → output_safety → END`  
**moderation** workflow: `classify → (assess_context | make_decision) → format_output → END`  
**engagement** workflow: `fetch_posts → process_posts → send → END`

### LLM Providers
- **Primary:** Azure OpenAI (`gpt-5-mini` for moderation, plus the configured health-nav and embedding deployments) via `langchain-openai`
- **Moderation safety layer:** Azure AI Content Safety runs before `gpt-5-mini`; unavailable safety analysis fails closed to human review
- **Vector store:** Qdrant for semantic search (health-nav retrieval, engagement matching)

### Observability
- LangSmith tracing (optional; configured via `LANGSMITH_API_KEY` env var)
- JSON structured logging with context binding
- Trace IDs correlated across requests

## Deployment

- GitHub Actions workflows in `.github/workflows/` deploy to **Azure Container Apps**
- Deploys are path-filtered: changes to `shared/` trigger both agent workflows
- Trigger: push to `dev` branch or manual `workflow_dispatch`
- Auth: OIDC federated credentials (no stored secrets)
- Service-to-service auth uses `X-Service-Token` header

## Key Conventions

- Keep reusable clients, schemas, and utilities in `shared/`; keep agent-specific graph logic, nodes, and prompts inside `app/`
- Prototype/experimental retrieval work lives under `app/prototypes/` (health-nav only)
- Copy `.env.example` → `.env` in each agent directory before running locally
- Each agent exposes `/v1/health` for health checks
