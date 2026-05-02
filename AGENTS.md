# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python monorepo for PeerLiv agent services. Shared code lives in `shared/`, including base config, tracing, MCP client helpers, internal API clients, and reusable schemas. Services are grouped by domain: `health-nav/`, `moderation/`, `engagement/`, and `mcp-server/`. Each service keeps runtime code under `app/`; common subfolders include `app/graph/`, `app/nodes/`, `app/schemas/`, `app/services/`, and `app/prompts/`. Tests currently live mainly in `health-nav/tests/`. Deployment workflows are in `.github/workflows/`.

## Build, Test, and Development Commands

Run all compose-managed local services from the repository root:

```powershell
docker-compose up --build
```

For service-local development, create a virtual environment inside that service and install dependencies:

```powershell
cd health-nav
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run FastAPI apps with Uvicorn from the service directory, for example:

```powershell
uvicorn app.main:app --reload --port 8000
```

Run tests where present:

```powershell
cd health-nav
pytest
```

## Coding Style & Naming Conventions

Use Python with 4-space indentation, type hints for public functions, and `snake_case` for modules, functions, variables, and test files. Keep request/response models in `schemas`, external integrations in `services`, and workflow logic in `graph` or `nodes`. Prefer small, explicit functions over broad utility modules. No repository-wide formatter is configured; keep imports tidy and follow the surrounding file style.

## Testing Guidelines

Use `pytest` for new tests and name files `test_*.py`. Keep tests deterministic by mocking LLM calls, LangSmith tracing, network requests, and Qdrant access unless the test is explicitly an integration or smoke test. Place service-specific tests under that service's `tests/` directory and add focused coverage for graph node outputs, API validation, safety behavior, and shared-client changes.

## Commit & Pull Request Guidelines

Recent commits use short imperative messages, often with conventional prefixes such as `chore:` or `fix:`. Examples: `chore: add engagement agent` and `fix: validate service token header`. Pull requests should include a concise summary, affected services, configuration changes, test evidence, and linked issues. Include screenshots or sample API responses when behavior changes are visible to users or operators.

## Security & Configuration Tips

Do not commit real `.env` files, API keys, service tokens, or LangSmith/OpenAI credentials. Use each service's `.env.example` as the contract for required settings. Each agent uses `MCP_SERVICE_TOKEN` to call `mcp-server`; the server maps those tokens to per-agent identities for tool authorization.
