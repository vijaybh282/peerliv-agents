# Health-Nav Scripts

Run these commands from the `health-nav` folder. Most scripts use the same settings as the agent service, loaded from environment variables or `.env`.

```powershell
cd D:\PeerLiv\peerliv-agents\health-nav
.\.venv\Scripts\python.exe <script> --help
```

## Common Prerequisites

- Install dependencies: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
- Start or configure Qdrant with `QDRANT_URL` and optional `QDRANT_API_KEY`.
- Configure Azure embeddings for semantic indexing/search:
  - `AZURE_OPENAI_ENDPOINT`
  - `AZURE_OPENAI_API_KEY`
  - `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`
  - optional `AZURE_OPENAI_EMBEDDING_MODEL`
  - optional `AZURE_OPENAI_EMBEDDING_DIMENSIONS`
- Configure PeerLiv API access when a script reads SQL-backed post data:
  - `PEERLIV_API_BASE`, default `https://localhost:7025`
  - `PEERLIV_INTERNAL_API_TOKEN` when the internal API requires it

## `index_qdrant_posts.py`

Backfills eligible PeerLiv posts from the ASP.NET API into the Qdrant semantic post index.

Use this when you need to create or refresh the semantic post collection from SQL-backed posts.

```powershell
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --dry-run --limit 10 --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --limit 1000 --batch-size 250 --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --recreate --api-base http://localhost:5169
```

Useful options:

- `--dry-run` fetches candidate posts without writing to Qdrant.
- `--limit 0` indexes all eligible posts. This is the default.
- `--batch-size 500` controls API fetch and indexing batch size.
- `--community-id diabetes` indexes only one community/category.
- `--recreate` recreates the Qdrant collection before the first indexed batch.
- `--api-base <url>` overrides `PEERLIV_API_BASE` for this run.

## `backfill_qdrant_posts.py`

Compatibility wrapper around `index_qdrant_posts.py`. It imports and runs the same main function, so it accepts the same arguments.

```powershell
.\.venv\Scripts\python.exe scripts\backfill_qdrant_posts.py --dry-run --limit 10 --api-base http://localhost:5169
```

Prefer `index_qdrant_posts.py` for new usage because its name is more explicit.

## `sync_qdrant_post_event.py`

Applies one post outbox-style event to the Qdrant semantic index.

Use this to test incremental sync behavior for a single post after create/update/delete/moderation changes.

```powershell
.\.venv\Scripts\python.exe scripts\sync_qdrant_post_event.py --event-type PostCreated --post-id <post-id> --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\sync_qdrant_post_event.py --event-type PostUpdated --post-id <post-id> --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\sync_qdrant_post_event.py --event-type PostDeleted --post-id <post-id> --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\sync_qdrant_post_event.py --event-type PostModerationStatusChanged --post-id <post-id> --api-base http://localhost:5169
```

The script fetches the current post payload from the internal API when needed. If a non-delete event cannot fetch the post, it treats the event as a delete from the semantic index.

## `search_qdrant_posts.py`

Runs a direct semantic search against the Qdrant post index.

Use this for quick local checks after indexing, payload/schema debugging, or comparing semantic results against current internal search.

```powershell
.\.venv\Scripts\python.exe scripts\search_qdrant_posts.py --query "blood sugar spikes after dinner"
.\.venv\Scripts\python.exe scripts\search_qdrant_posts.py --query "thyroid fatigue" --top-k 10 --community-id thyroid
.\.venv\Scripts\python.exe scripts\search_qdrant_posts.py --query "PCOS hair fall" --json
```

Useful options:

- `--query` is required.
- `--top-k 5` controls result count.
- `--community-id <id-or-slug>` filters to one community/category.
- `--json` prints machine-readable output.

## `compare_post_search.py`

Compares three retrieval paths for post search:

- current internal PeerLiv post search
- Qdrant semantic search
- experimental hybrid merge using reciprocal rank fusion

Use this for retrieval tuning, benchmark comparisons, and generating report artifacts.

```powershell
.\.venv\Scripts\python.exe scripts\compare_post_search.py --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\compare_post_search.py --query "blood sugar spikes after dinner" --query "thyroid fatigue" --top-k 5 --show-excerpts
.\.venv\Scripts\python.exe scripts\compare_post_search.py --output-json reports\ragas\post-search-hybrid-comparison.json --output-markdown reports\ragas\post-search-hybrid-comparison.md
```

Useful options:

- `--benchmark-file evals\ragas_cases\post_search_comparison_queries.json` sets the case file. This is the default.
- `--query <text>` can be repeated and overrides the benchmark file.
- `--community-id <id-or-slug>` applies one community/category to every case.
- `--top-k 5` sets final result count.
- `--hybrid-fetch-k <n>` fetches more candidates from each source before merging.
- `--rrf-k 60`, `--current-weight 1.0`, and `--qdrant-weight 1.0` tune hybrid ranking.
- `--semantic-review-score 0.72` sets the review flag threshold; it does not filter results.
- `--json` or `--markdown` prints the full report to stdout.
- `--output-json <path>` and `--output-markdown <path>` write report files.
- `--show-excerpts` includes excerpts in console output.

## Typical Workflows

### Validate Qdrant Search Locally

```powershell
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --dry-run --limit 10 --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --limit 100 --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\search_qdrant_posts.py --query "blood sugar spikes after meals" --json
```

### Compare Current Search and Hybrid Search

```powershell
.\.venv\Scripts\python.exe scripts\compare_post_search.py --api-base http://localhost:5169 --show-excerpts
.\.venv\Scripts\python.exe scripts\compare_post_search.py --output-json reports\ragas\post-search-hybrid-comparison.json --output-markdown reports\ragas\post-search-hybrid-comparison.md
```

### Test One Incremental Sync Event

```powershell
.\.venv\Scripts\python.exe scripts\sync_qdrant_post_event.py --event-type PostUpdated --post-id <post-id> --api-base http://localhost:5169
.\.venv\Scripts\python.exe scripts\search_qdrant_posts.py --query "<terms from the post>" --json
```
