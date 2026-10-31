# Dev and prod settings

How settings are kept apart between **dev** and **prod**, what each environment holds, and what to check when
they drift. **No secret value appears here**, only names, and non-secret values that are specific to an
environment (collection names, deployment names, host names).

Last checked against Azure on 2026-10-30. Re-check any time with `bash scripts/compare_environments.sh`.

## Where each setting lives

| Part | Dev | Prod | Where the values are |
|---|---|---|---|
| Assistant services (health-nav, moderation, engagement, mcp-server) | Container Apps in `hc-dev-rg` | Container Apps `*-prod` in `hc-prod-rg` | On the Container App: environment variables, and keys as Container App **secrets** referenced with `secretref:`. The deploy workflows only swap the image, so they never overwrite settings. |
| .NET API | App Service `hc-api-dev` | App Service `peerliv-api-prod` | App Service application settings (a double underscore stands for a colon, e.g. `InternalAi__ServiceToken`). Prod also reads some secrets from Key Vault `peerliv-vault`. `appsettings.json` holds only non-secret defaults. |
| Website | GitHub variables `DEV_*` | GitHub variables `PROD_*` | Baked in at build time by the develop and main workflows. |
| CI tests and benchmarks | GitHub `dev` environment secrets | none, on purpose | CI only ever talks to dev. |
| A developer's machine | `health-nav/.env` (git-ignored) | should not exist | Dev values. |

## Rules

1. **The platform is the source of truth.** Real values live on the Container App or App Service, never in a file in
   the repo. Names are identical in every environment; only values differ.
2. **Non-secret settings are plain environment variables; secrets are Container App secrets** (`secretref:`),
   ideally Key Vault references. Prod already works this way. Dev currently stores nearly everything as a
   secret, which hides harmless values such as `APP_ENV`; new settings in dev should follow the prod convention.
3. **Defaults in code must be safe or inert, and never a prod value.** Environment-specific behaviour is switched on
   explicitly on that environment's app. For example, the dev deploy sets `POST_SYNC_ENABLED` and
   `LIVE_JUDGE_ENABLED` (see `.github/workflows/deploy-health-nav.yml`); prod opts in by setting them on the app.
4. **Never reuse a secret across environments.** Dev and prod have separate Qdrant clusters and should have separate
   service tokens.
5. **Keep prod secrets off laptops.** A local `.env` is a dev file, and `load_dotenv` never overrides a variable that
   is already set, so a setting you forget to export silently falls back to dev. Run prod work where the secrets
   already live (for example the prod assistant's own `POST /v1/experimental/posts/index-all`), or use a terminal
   where you have exported **every** setting. `scripts/index_qdrant_posts.py` prints its target and asks before
   it writes.
6. **Confirm what is running.** `GET /v1/experimental/posts/switches` (with the service token) shows the live
   switch values; `bash scripts/compare_environments.sh` compares dev and prod settings by name.

## Changing a setting

Do this yourself in a terminal after `az login`. Never paste a secret into chat, an issue or a file.

```bash
# a plain setting
az containerapp update -n peerliv-health-nav-prod -g hc-prod-rg --set-env-vars NAME=value

# a secret, then point a setting at it
az containerapp secret set -n peerliv-health-nav-prod -g hc-prod-rg --secrets my-secret=<value>
az containerapp update -n peerliv-health-nav-prod -g hc-prod-rg --set-env-vars NAME=secretref:my-secret

# API (App Service)
az webapp config appsettings set -n peerliv-api-prod -g hc-prod-rg --settings InternalAi__ServiceToken=<value>
```

A change creates a new revision (about a minute) and nothing is reloaded in a running process.

## Intended differences

| Setting | Dev | Prod | Why |
|---|---|---|---|
| `APPLICATIONINSIGHTS_CONNECTION_STRING`, `AZURE_AI_PROJECT_ENDPOINT`, `AZURE_OBSERVABILITY_ENABLED`, `OTEL_SERVICE_NAME`, `PEERLIV_TRACE_CONTENT_ENABLED`, `PEERLIV_TRACE_SAMPLE_RATE` | set | not set | Dev-only observability experiments. |
| `POST_SYNC_ENABLED`, `LIVE_JUDGE_ENABLED` (health-nav) | `true`, set by the dev deploy | not set (off) | Opt in on prod deliberately. |
| `APP_ENV` | `dev` | `prod` | Service auth fails closed outside dev/local/test. |
| `QDRANT_URL`, `QDRANT_API_KEY` | dev cluster | prod cluster (`4b3964bc-…`, Mumbai) | Separate clusters. |
| `QDRANT_POSTS_COLLECTION` | `peerliv_peer_posts` | `peerliv_posts_prod` | Production's name for the posts index used by health-nav. |
| `QDRANT_MEMBER_PROFILES_COLLECTION` | `peerliv_member_profiles_dev` | `peerliv_member_profiles_prod` | Engagement member-interest vectors. Profiles are refreshed after member post activity. |
| `PEERLIV_API_BASE` | dev API | prod API | Each environment talks to its own API. |

Prod values worth knowing (non-secret): Azure OpenAI chat deployment `peerliv-chat`, embedding deployment
`peerliv-embeddings`, model `text-embedding-3-small`, API version `2024-02-01`. **The posts index must be built with the
same embedding deployment, model and dimensions the service uses at query time.**

## Differences to review

These are not necessarily mistakes, but each should be a decision rather than an accident.

- **moderation:** prod has `PEERLIV_INTERNAL_API_TOKEN` and `MCP_*`; dev has neither, so dev moderation cannot make the
  same calls prod can.
- **engagement:** unanswered posts come from the SQL-backed internal API through MCP. Candidate member profiles are
  ranked in the environment's `QDRANT_MEMBER_PROFILES_COLLECTION`; Azure AI Search is not part of this path.
- **health-nav:** `INCREMENTAL_POST_INDEXER_ENABLED=false` still exists on prod; the setting was replaced by
  `POST_SYNC_ENABLED` and is ignored.
- **dev stores `MCP_SERVICE_TOKEN` (health-nav) as plain text.** It should be a secret.
- **Prod has two API App Services** (`hc-api` and `peerliv-api-prod`); only `peerliv-api-prod` is deployed from `main`.
- **The API's `InternalAi:ServiceToken`** is the token the assistant services send to the API's internal endpoints.
  It must be set per environment as an App Service setting with a different value in dev and prod, and must not be
  committed in `appsettings.json`. Prod has no such setting on the App Service or in Key Vault; see the follow-up
  on rotating it.
