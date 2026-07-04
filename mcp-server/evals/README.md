# MCP Server Evaluations

This folder contains offline deterministic evaluation suites for the MCP server.

## Deterministic contract evals

Run from the repository root:

```powershell
mcp-server\.venv\Scripts\python.exe mcp-server\evals\deterministic\run_contract_evals.py
```

The runner uses fixture cases from `mcp-server/evals/deterministic_cases/` and writes
`mcp-server/reports/deterministic/mcp_contract_results.json`.

The suite is intentionally offline:

- no live API calls
- no live Azure/Search calls
- no LLM calls
- no LangSmith tracing

It validates the MCP server's server-side tool authorization matrix, community-id normalization
and validation, server import/registration coverage, and mocked downstream tool contracts.
