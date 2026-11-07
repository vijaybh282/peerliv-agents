# Feature switches

What you can turn off in an incident, and what members experience when you do. The authoritative
list is `app/feature_switches.py`; a test keeps this page, that list and the real settings in step.

## Changing a switch

Switches are environment variables on the Container App. Changing one starts a new revision, which
takes about a minute and needs **no code deploy**. Nothing is reloaded inside a running process.

```bash
az containerapp update -n peerliv-health-nav -g hc-dev-rg --set-env-vars RAG_PEER_POSTS_ENABLED=false
```

Use `peerliv-health-nav-prod` and `hc-prod-rg` for production. The dev deploy workflow sets
`POST_SYNC_ENABLED=true`, `LIVE_JUDGE_ENABLED=true`, `CONDENSE_QUESTION_ENABLED=true`, `QUALIFIER_CHECK_ENABLED=true` and `PROMPT_SHIELDS_ENABLED=true` on every dev deploy; no other switch is touched by a deploy, so a change
you make stays until you change it back.

## Confirming it took effect

```bash
curl -s -H "x-service-token: $SERVICE_TOKEN" \
  https://<health-nav-host>/v1/experimental/switches
```

Returns every switch with its live value on the revision serving traffic, its default, and whether
it differs from the default. Every trace also records the values under
`traceMetadata.versions.switches`, so you can see which switches were set when an answer was given.

## The switches

| Variable | Default | Controls | When it is off |
|---|---|---|---|
| `RAG_PEER_POSTS_ENABLED` | on | All retrieval of community posts: explicit post searches and the peer section of educational answers. | Members are told community search is temporarily switched off; educational answers drop the peer section. |
| `RAG_TRUSTED_KNOWLEDGE_ENABLED` | on | Retrieval of clinician-approved educational articles. | The educational section says the library is temporarily switched off. Peer posts are unaffected. |
| `RAG_TRUSTED_ENFORCE_REFRESH_DATE` | on | Hiding approved articles whose review has expired. | Expired articles are shown again. **Do not turn off in normal operation.** |
| `USE_HYBRID_SEARCH` | off | Fusing keyword results from the PeerLiv API with vector results. | Vector search only (as good in the benchmark, and faster). |
| `SEMANTIC_LLM_RERANK_ENABLED` | off | Asking the chat model to reorder the closest posts (one extra model call per search). | Posts stay in embedding order. |
| `SEMANTIC_VALIDATE_POSTS` | on | Asking the PeerLiv API which found posts are still visible. | Deleted or removed posts can appear until the next sync removes them. **Leave on.** |
| `SEMANTIC_DEDUPE_RESULTS` | on | Showing a post once when the index holds copies. | Duplicate posts can appear in one answer. |
| `QUERY_TRANSLATION_ENABLED` | on | Translating messages in other scripts to English first. | Such messages are used as written; search finds little. The self-harm word list for those scripts still works. |
| `POST_SYNC_ENABLED` | off (dev: on) | The background job that indexes new and edited posts and removes deleted ones. | The index changes only on a manual sync or rebuild. |
| `INDEX_POST_REPLIES` | off | Embedding a digest of each post's replies when indexing. | Only the post itself is embedded. |
| `SEMANTIC_RESPONSE_CACHE_ENABLED` | off | Reusing cached educational answers for similar questions. | Every educational question is answered fresh. |
| `RAG_HARD_BUDGET_EXCEEDED` | off | A cost saver: fewer posts and articles retrieved per answer. | Normal result counts. |
| `LIVE_SAMPLING_ENABLED` | on | Marking a share of real answers for human review (a field on the trace). | No answers are marked for review. Answers and traces are otherwise unchanged. |
| `LIVE_JUDGE_ENABLED` | off (dev: on) | A model reading each sampled answer and scoring it (one extra model call per sampled answer, after the member has the answer). | Sampled answers are marked but not scored; reviewers read them unfiltered by score. |
| `CONDENSE_QUESTION_ENABLED` | off (dev: on) | A model rewriting a vague follow-up ("what about for kids?") into a standalone question using the last few exchanges (one small model call, only for follow-ups no rule already handles). | A vague follow-up is searched and classified as written, with only the last-turn memory and the follow-up rules to help. |
| `QUALIFIER_CHECK_ENABLED` | off (dev: on) | After a follow-up that added a detail ("what about for kids?"), a model checking whether any post found is actually about that detail (one small model call, only for rewritten follow-up searches that found posts). | The posts found are shown with the normal introduction even when none is about the added detail. |
| `PROMPT_SHIELDS_ENABLED` | off (dev: on) | Azure AI Content Safety Prompt Shields reading each member message for prompt-injection attacks (one service call per message, before the rewrite and classify steps). Needs `AZURE_CONTENT_SAFETY_ENDPOINT` (and a key, or the app's managed identity with the Cognitive Services User role); without it the check is skipped. | Only the phrase rules check messages for prompt injection; paraphrased, role-play and encoded attacks are not caught. |
| `TRACE_VERSION_LOOKUP_ENABLED` | on | Background lookups that record index and knowledge-base versions in traces. | Traces show those two versions as unknown. |

## Not switchable, on purpose

The crisis and red-flag gate (including its handling of look-alike letters, spacing and leetspeak),
the output safety check, and the rule that retrieval is skipped for red flags. Turning off the
safety floor is never the right emergency response.

## Which switch for which problem

| Symptom | Try |
|---|---|
| Search is slow or timing out | `USE_HYBRID_SEARCH=false`, `SEMANTIC_LLM_RERANK_ENABLED=false` |
| Bad or wrong posts being shown | `RAG_PEER_POSTS_ENABLED=false` (stops all peer retrieval) |
| A bad educational article is being shown | `RAG_TRUSTED_KNOWLEDGE_ENABLED=false`, then deprecate the article |
| Non-English messages misbehave | `QUERY_TRANSLATION_ENABLED=false` |
| Embedding or model cost is spiking | `RAG_HARD_BUDGET_EXCEEDED=true`, `POST_SYNC_ENABLED=false` |
| Wrong posts after a rebuild | roll the index back: `python scripts/rollback_posts_index.py --yes` (not a switch) |

## Switches in the PeerLiv API (.NET)

Set these as App Service application settings (a double underscore stands for the colon, for example
`AgentService__Enabled`). Changing one restarts the app, about a minute, with no code deploy.

| Setting | Default | Effect when off | Verified |
|---|---|---|---|
| `AgentService__Enabled` | on | The whole assistant: the chat window shows its "temporarily unavailable" message and the API calls no agent. | Yes, existing tests cover the off state, including the trace it writes. |
| `AgentService__FrontendVisible` | on | Hides the assistant entry point in the UI. | Not tested here. |
| `AgentService__HealthProbeEnabled` | on | Skips the availability probe; the UI then discovers an unreachable agent only when a chat fails. | Existing tests cover the probe. |
| `ContentModeration__EnableAzurePreFilter` | on | Skips the Azure Content Safety pre-filter in post and reply moderation. | Not tested here; weakens moderation, so avoid. |
| `ContentModeration__EnableClaudeReview` | on | Skips the contextual review agent. | Not tested here; weakens moderation, so avoid. |

Moderation switches exist for outages of those services, not for convenience: with them off, content
is judged only by the remaining layers.
