# Repository Guidelines

## Project Structure & Module Organization

This repository contains the PeerLiv moderation agent, implemented as a FastAPI service. Application code lives in `app/`. The HTTP entrypoint is `app/main.py`, LangGraph orchestration is in `app/graph/`, node implementations are in `app/nodes/`, request and state models are in `app/schemas/`, prompt templates are in `app/prompts/`, and external service helpers are in `app/services/`. Tests should live in `tests/`; it is currently empty. Runtime configuration is loaded from `.env`, with expected keys documented in `.env.example`.

## Build, Test, and Development Commands

Create and activate a virtual environment before installing dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the API locally:

```powershell
uvicorn app.main:app --reload --port 8001
```

Check the health endpoint:

```powershell
Invoke-RestMethod http://localhost:8001/v1/health
```

Build the Docker image from the parent workspace, because the `Dockerfile` expects both `shared/` and `moderation/` directories:

```powershell
docker build -f moderation/Dockerfile -t peerliv-moderation .
```

## Coding Style & Naming Conventions

Use Python 3.12 style with 4-space indentation, type hints for public functions, and clear snake_case names for modules, functions, and variables. Keep API schemas in `app/schemas/`, prompt text in `app/prompts/`, and graph node behavior in `app/nodes/`. Preserve the startup ordering in `app/main.py`: LangSmith environment configuration must happen before LangChain or graph imports.

## Testing Guidelines

No test framework is currently configured in `requirements.txt`. When adding tests, prefer `pytest`, place files under `tests/` using `test_*.py`, and focus on request validation, graph node outputs, and authentication behavior. Keep external LLM calls mocked so tests are deterministic and do not require API keys.

## Commit & Pull Request Guidelines

Recent commits use short, imperative messages, often with a conventional prefix such as `chore:`. Follow that pattern, for example `chore: refine tracing defaults` or `fix: validate service token header`. Pull requests should include a concise summary, configuration changes, test evidence, and any relevant API examples or screenshots of endpoint responses.

## Security & Configuration Tips

Do not commit real `.env` values or service tokens. Update `.env.example` when adding configuration. The `/v1/moderation/review` endpoint checks `X-Service-Token` when `SERVICE_TOKEN` is set, so local and deployed clients must send the matching header.
