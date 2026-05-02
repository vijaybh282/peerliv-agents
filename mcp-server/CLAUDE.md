# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

FastMCP server that exposes PeerLiv's internal APIs as MCP tools and resources.
Agents connect via SSE at `/mcp`. Health check at `/v1/health`.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8003
```

Copy `.env.example` → `.env` and fill in tokens before running.

## Three safety properties to preserve

1. **Tool-boundary safety** — `get_author_context` is moderation-agent only; `get_unanswered_posts` / `get_member_recent_posts` are engagement-agent only. Enforced via `require_caller()` inside each tool, not in routing.
2. **Per-agent auth** — `auth.py` maps service tokens → agent identity strings at startup. Each agent has its own token.
3. **Tenant-aware validation** — `search_community_posts` rejects unknown `community_id` values before hitting the API. Add new slugs to `_KNOWN_COMMUNITIES` in `tools/community.py`.

## Adding a new tool

1. Write the async function in the appropriate `tools/*.py` file — call `require_caller()` if the tool is restricted.
2. Register it in `server.py` with `mcp.tool()(fn)`.
3. Add the new community slug to `_KNOWN_COMMUNITIES` if relevant.

## Adding a new resource

Use the `@mcp.resource("peerliv://...")` decorator in `server.py`. URI scheme: `peerliv://<category>/<identifier>`.
