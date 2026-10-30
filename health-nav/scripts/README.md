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
- `--recreate` rebuilds the whole index safely: it indexes every post into a new collection named `<QDRANT_POSTS_COLLECTION>_v<timestamp>` and only then points the `<QDRANT_POSTS_COLLECTION>` alias at it, so search keeps working throughout and a failed run changes nothing. The previous version is kept as a rollback and older ones are deleted. The first run after upgrading replaces the old plain collection with the alias, which takes a moment. It cannot be combined with `--limit` or `--community-id`.
- `--api-base <url>` overrides `PEERLIV_API_BASE` for this run.
- `--yes` skips the confirmation question (see below).

**It prints its target and asks before it writes.** Every run first prints which environment it is pointed at: `APP_ENV`, the host it reads posts from (`PEERLIV_API_BASE`), the Qdrant host and collection name it writes to, and the embedding deployment, model and dimensions. Only host names and names are shown, never a key or token. A run that writes (anything except `--dry-run`) then waits for you to type `yes`; with no terminal to ask, or without `--yes`, it writes nothing and exits. This exists because a setting you did not export falls back to the local `.env` (which normally holds dev values), so a run meant for production could otherwise read dev posts or write to the dev cluster. **Always do a `--dry-run` first and read the target block.**

The collection name is a setting (`QDRANT_POSTS_COLLECTION`), not code. The embedding deployment, model and dimensions must be the same ones the running service uses for search queries, or search will not find what was indexed.

### Building the production index

Production reads its posts through the production API, so a run from your own machine needs these set in the terminal first (type them yourself; never paste them anywhere else): `PEERLIV_API_BASE` and `PEERLIV_INTERNAL_API_TOKEN` (production), `QDRANT_URL` and `QDRANT_API_KEY` (the production cluster), `QDRANT_POSTS_COLLECTION` (for example `peerliv-prod`), and the `AZURE_OPENAI_*` embedding settings the production service uses. Then:

```powershell
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --dry-run          # read the target block; check the post count
.\.venv\Scripts\python.exe scripts\index_qdrant_posts.py --recreate        # type yes when the target is right
```

If a collection with the name `QDRANT_POSTS_COLLECTION` already exists on the cluster (for example one created by hand in the Qdrant console), the first `--recreate` deletes it and puts the alias in its place; the data lives in `<name>_v<timestamp>`. Do not keep anything else in a collection with that name.

## `backfill_qdrant_posts.py`

Compatibility wrapper around `index_qdrant_posts.py`. It imports and runs the same main function, so it accepts the same arguments.

```powershell
.\.venv\Scripts\python.exe scripts\backfill_qdrant_posts.py --dry-run --limit 10 --api-base http://localhost:5169
```

Prefer `index_qdrant_posts.py` for new usage because its name is more explicit.

## `trusted_knowledge.py`

Authoring path for the **trusted knowledge** lane: the approved educational content the assistant shows under "General educational information". Reviewers write chunks in a CSV or JSON file, the tool checks them, stores them as **drafts**, a named reviewer approves each one, and the indexer publishes the approved ones to Qdrant.

Nothing becomes visible to users until a reviewer approves it. Importing never approves.

```powershell
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py template my-chunks.csv      # empty CSV with the right columns
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py validate my-chunks.csv      # offline check, contacts nothing
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py import my-chunks.csv --dry-run
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py import my-chunks.csv        # stores drafts
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py list --status draft --full  # what a reviewer reads
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py review hba1c-basics --decision approve --reviewer "Dr A Rao"
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py index --dry-run
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py index                       # publish approved chunks to Qdrant
```

`--api-base <url>` goes before the command: `trusted_knowledge.py --api-base https://localhost:7025 list`. Without it the tool uses `PEERLIV_API_BASE` and sends `PEERLIV_INTERNAL_API_TOKEN`. Against a local API with a self-signed certificate set `INTERNAL_API_VERIFY_SSL=false`. `index` also needs the Azure embedding settings and `QDRANT_*`.

The .NET API must include the trusted knowledge routes (`api/internal/ai/trusted-knowledge`). An older API answers 404 and the tool says so.

### File format

One row per chunk. CSV (UTF-8, Excel's "CSV UTF-8" works) or JSON (a list of objects, or `{"items": [...]}`; camelCase keys such as `chunkText` are accepted).

| Column | Required | Notes |
|---|---|---|
| `knowledge_id` | yes | Stable id: lowercase letters, digits, `.` `_` `-`, 3-119 characters, for example `hba1c-basics`. Importing the same id again updates that chunk. |
| `condition` | yes | For example `diabetes`, `pcos`, `thyroid`. Up to 120 characters. |
| `category` | yes | One of the categories below. Decides how the assistant may use the chunk. |
| `title` | yes | Up to 240 characters. |
| `chunk_text` | yes | The text shown to users. One idea per chunk, ideally under 1,500 characters. Hard limit 5,500. |
| `source_name` | yes | Who published it. Shown to users. |
| `source_url` | yes | `http` or `https` link to the source. |
| `source_published_at_utc` | no | `2025-03-01` or a full ISO date. |
| `source_license_notes` | no | For example the licence the source allows. |

Any other column is an error, so nobody assumes a status was set by the file.

| Category | Meaning | Trust level |
|---|---|---|
| `condition_basic` | What a condition is | trusted education |
| `terminology` | What a term or test means | trusted education |
| `doctor_questions` | Questions to ask a doctor | trusted education |
| `appointment_tracking` | What to track before an appointment | trusted education |
| `lifestyle_context` | General lifestyle context | trusted education |
| `when_to_see_doctor` | When to seek care | safety routing |
| `red_flags` | Warning signs needing urgent care | safety routing |
| `crisis_resource` | Helplines and crisis support | safety routing |

`red_flags` and `crisis_resource` chunks are ranked first and shown as urgent guidance. Have a clinician sign them off before approving.

### What a chunk may not say

Rows are rejected (`prohibited_medical_advice`) when the title or text contains dosage or unit words (`dose`, `dosage`, `mg`, `mcg`, `unit`), advice to start, stop, switch or change a medicine, "which medicine is best", diagnosis language (`you have`, `diagnose`), lab interpretation ("your HbA1c means"), advice to ignore or go against a doctor, diet or meal plans, exercise prescriptions, recommending fertility treatment, or a supplement said to treat, cure or replace something. These are word rules, so an innocent mention of "units" is rejected too; reword it. The same rules run in the API and in the indexer.

### Lifecycle

```
import -> draft --approve--> approved --deprecate--> deprecated (never shown again)
          |                      |  \
          +--reject--> rejected  |   +-- edited by a new import: back to draft
                                 +-- approve again: renews the refresh date
```

- Approval records the date and a re-review date, 180 days by default (`--refresh-days 30-365`). After that date the chunk drops out of the next `index`. `list --status approved` marks these `[PAST REFRESH DATE]`. Renew a chunk by approving it again.
- Approval re-checks the stored text against the rules.
- Editing an approved chunk through a new import returns it to draft. The import output says so.
- A deprecated id cannot be imported again; use a new `knowledge_id`.
- The reviewer name is written to the API log. It is not stored in the database, so keep your own record of who approved what until a column exists.

### Publishing

`index` rebuilds the Qdrant trusted knowledge collection from the approved chunks, so edited and deprecated chunks disappear. It does nothing when there are no approved chunks, so an empty table cannot wipe the collection, and it stops without touching Qdrant if any approved chunk breaks the rules. Re-run it after every approval, deprecation or expiry.

Exit codes: `0` ok, `1` the file or the API rejected something, `2` the API could not be reached or errored.

## `medlineplus_import.py`

Builds **draft** trusted knowledge from [MedlinePlus](https://medlineplus.gov) health topics, so clinicians review and approve text instead of writing every chunk from scratch. It only writes a file; it does not touch the PeerLiv API and publishes nothing. Load the file with `trusted_knowledge.py` (below).

```powershell
.\.venv\Scripts\python.exe scripts\medlineplus_import.py build --output medlineplus-drafts.json --rejects medlineplus-rejects.json
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py validate medlineplus-drafts.json
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py --api-base <api-url> import medlineplus-drafts.json --dry-run
.\.venv\Scripts\python.exe scripts\trusted_knowledge.py --api-base <api-url> import medlineplus-drafts.json     # stores drafts
.\.venv\Scripts\python.exe scripts\medlineplus_import.py find thyroid                                          # topic ids for the list
```

`--xml <file>` uses a MedlinePlus `mplus_topics_*.xml` you already have instead of downloading one; `--cache-dir` sets where the download is kept (one download per day's file); `--contact <email>` is added to the User-Agent so NLM can reach you.

**Cost and terms.** MedlinePlus's web service and XML files are free, with no key or registration. NLM asks for attribution and publishes the files once a day (Tuesday to Saturday), so one download a day is plenty. Health-topic summaries are public domain. **A.D.A.M. encyclopedia articles and ASHP drug monographs are copyrighted by third parties and must not be ingested; this tool reads health-topic summaries only.** The attribution is carried in each row's `source_name` and `source_license_notes`, and answers show "Source: MedlinePlus (U.S. National Library of Medicine)".

**Which topics.** `medlineplus_topics.json` lists them (id, the title it had when written, the condition label, the community). Edit it to add or remove topics. It deliberately leaves out Suicide and Self-Harm (crisis handling needs India-specific resources and its own clinician review) and the medicine topics. A topic whose title has changed since the list was written is still imported, with a warning.

**What comes out.** One `condition_basic` chunk per topic, with id `medlineplus.<topic id>` (a long topic becomes `.p2`, `.p3`... parts; the parts of one topic are all imported or none are). The text is MedlinePlus's own, as plain text. Rows have no review status, so the API stores them as drafts, and **a named clinician must approve each one** (`trusted_knowledge.py review`) before it can reach the assistant. Re-running later is safe: unchanged topics are skipped, and a topic whose text changed upstream comes back as a draft even if it was approved.

**Topics that are left out.** A topic whose text trips the content rules (`prohibited_medical_advice`: dosage or unit words, "diagnose"/"you have", starting or stopping medicines, and so on) is **not imported, reworded or forced through**. It is listed with the phrase that tripped the rule, and `--rejects` saves the list. The rules are written for short, clinician-authored chunks, so general patient-education text trips them often ("If you have diabetes...", "mg/dL" in lab ranges). Whether to change a rule, or have a clinician write a compliant version of a topic, is a clinical decision. Rule changes must be made in both `models.py` here and `TrustedKnowledgeRules.cs` in the API, and each has tests.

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
