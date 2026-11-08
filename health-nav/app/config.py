import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv() -> bool:
        return False


load_dotenv()


def _env(name: str, default: str = "") -> str:
    """An environment value without stray whitespace.

    Secrets pasted or piped into a CI or portal setting often gain a trailing line break, which
    makes a URL unparseable or an auth header invalid and fails far from the cause. Strip it here.
    """
    return os.getenv(name, default).strip()


class Settings:
    app_env: str = os.getenv("APP_ENV", "dev")
    # Set at image build time (see the Dockerfile) so a trace can say which build produced an answer.
    git_sha: str = os.getenv("GIT_SHA", "unknown")
    # Traces record which posts index and knowledge-base version were live; that needs two small
    # Qdrant lookups every few minutes. Switch off only where there is no Qdrant (unit tests).
    trace_version_lookup_enabled: bool = os.getenv("TRACE_VERSION_LOOKUP_ENABLED", "true").lower() != "false"
    # Mark a share of real answers for human review (a field on the trace; see app/services/sampling.py).
    # Ordinary traffic is sampled at LIVE_SAMPLE_RATE; frequent problem cases (no result, generic
    # fallback reply, keyword fallback) at LIVE_SAMPLE_PROBLEM_RATE; rare risky ones (crisis, red
    # flag, failed search, translated) always.
    live_sampling_enabled: bool = os.getenv("LIVE_SAMPLING_ENABLED", "true").lower() != "false"
    live_sample_rate: float = float(os.getenv("LIVE_SAMPLE_RATE", "0.05"))
    live_sample_problem_rate: float = float(os.getenv("LIVE_SAMPLE_PROBLEM_RATE", "0.25"))
    # A model reads each sampled answer and scores it (app/services/answer_judge.py). Off by default:
    # it costs one model call per sampled answer. Only answers that sampling marked are judged, and
    # LIVE_JUDGE_MAX_PER_HOUR bounds the calls if a burst of always-sampled answers arrives.
    live_judge_enabled: bool = os.getenv("LIVE_JUDGE_ENABLED", "false").lower() == "true"
    live_judge_max_per_hour: int = int(os.getenv("LIVE_JUDGE_MAX_PER_HOUR", "60"))
    live_judge_timeout_seconds: float = float(os.getenv("LIVE_JUDGE_TIMEOUT_SECONDS", "25"))
    # Empty means the normal chat deployment. A different (stronger) model than the one that wrote
    # the answers is the better judge; set it here without touching the chat model.
    live_judge_deployment: str = _env("LIVE_JUDGE_DEPLOYMENT", "")
    # Turn a vague follow-up ("what about for kids?") into a standalone question using the last few
    # exchanges the API sends, before intent rules and search run (app/services/condense.py). Off by
    # default: it adds one small model call to follow-ups that no rule already handles. Skipped for
    # messages that make sense alone, for rule-handled follow-ups, and for any safety route.
    condense_question_enabled: bool = os.getenv("CONDENSE_QUESTION_ENABLED", "false").lower() == "true"
    condense_max_history_turns: int = int(os.getenv("CONDENSE_MAX_HISTORY_TURNS", "4"))
    condense_timeout_seconds: float = float(os.getenv("CONDENSE_TIMEOUT_SECONDS", "6"))
    # After a follow-up that added a detail ("what about for kids?"), ask one small model call whether
    # any post found is actually about that detail, and say so when none is instead of presenting the
    # general results as an answer (app/services/qualifier.py). Off by default: one extra call.
    qualifier_check_enabled: bool = os.getenv("QUALIFIER_CHECK_ENABLED", "false").lower() == "true"
    qualifier_check_timeout_seconds: float = float(os.getenv("QUALIFIER_CHECK_TIMEOUT_SECONDS", "5"))
    # Ask Azure AI Content Safety Prompt Shields whether the member's message is a prompt-injection
    # attack, before it is rewritten or classified (app/nodes/prompt_shield.py). One call per message.
    # A flagged message gets the generic reply. If the service is slow, down or not configured the
    # message carries on, with the phrase rules as the only check. Off by default; needs the endpoint
    # below, with a key or else the app's managed identity (Cognitive Services User role).
    prompt_shields_enabled: bool = os.getenv("PROMPT_SHIELDS_ENABLED", "false").lower() == "true"
    prompt_shields_timeout_seconds: float = float(os.getenv("PROMPT_SHIELDS_TIMEOUT_SECONDS", "3"))
    azure_content_safety_endpoint: str = _env("AZURE_CONTENT_SAFETY_ENDPOINT", "")
    azure_content_safety_key: str = _env("AZURE_CONTENT_SAFETY_KEY", "")
    # The AI Evaluation Workbench scores each distinct case this many times and shows the mean. One run
    # of a RAGAS metric is one model verdict per post, and on identical input it was seen to move
    # between 0.2 and 1.0, so a single run is too noisy to pass or fail a case on. Cost is this many
    # RAGAS runs per distinct case (identical cases are scored once). 1 turns averaging off.
    workbench_ragas_samples: int = max(1, int(os.getenv("WORKBENCH_RAGAS_SAMPLES", "3")))
    # How the workbench scores context_precision. "topical" (default): a yes/no per retrieved post, "is
    # this post about what the member searched for?", at temperature 0 (app/services/topical_precision.py).
    # It gave identical verdicts on 5 repeats. "ragas": RAGAS's reference-based prompt, which gave 0.2
    # to 1.0 on identical input because its reference is an expectation sentence, not an answer.
    workbench_precision_judge: str = os.getenv("WORKBENCH_PRECISION_JUDGE", "topical").strip().lower()
    service_token: str = _env("SERVICE_TOKEN", "")
    mcp_server_url: str = _env("MCP_SERVER_URL", "http://localhost:8003/mcp")
    mcp_service_token: str = _env("MCP_SERVICE_TOKEN", "")
    mcp_verify_ssl: bool = os.getenv("MCP_VERIFY_SSL", "true").lower() != "false"
    peerliv_internal_api_token: str = _env("PEERLIV_INTERNAL_API_TOKEN", "")
    peerliv_api_base: str = _env("PEERLIV_API_BASE", "https://localhost:7025")
    # Calls to the .NET API carry PEERLIV_INTERNAL_API_TOKEN, so TLS is verified by default.
    # Set INTERNAL_API_VERIFY_SSL=false only for a local API using a self-signed dev certificate.
    internal_api_verify_ssl: bool = os.getenv("INTERNAL_API_VERIFY_SSL", "true").lower() != "false"

    azure_openai_endpoint: str = _env("AZURE_OPENAI_ENDPOINT", "")
    azure_openai_api_key: str = _env("AZURE_OPENAI_API_KEY", "")
    azure_openai_deployment: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
    azure_openai_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
    azure_openai_embedding_deployment: str = os.getenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "",
    )
    azure_openai_embedding_model: str = os.getenv(
        "AZURE_OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )
    azure_openai_embedding_dimensions: str = os.getenv(
        "AZURE_OPENAI_EMBEDDING_DIMENSIONS",
        "",
    )

    langsmith_tracing: str = os.getenv("LANGSMITH_TRACING", "true")
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv(
        "LANGSMITH_PROJECT",
        f"peerliv-chat-agent-{os.getenv('APP_ENV', 'dev')}",
    )
    langsmith_runtime_project: str = os.getenv(
        "LANGSMITH_RUNTIME_PROJECT",
        langsmith_project,
    )
    langsmith_evals_project: str = os.getenv(
        "LANGSMITH_EVALS_PROJECT",
        f"peerliv-health-nav-evals-{os.getenv('APP_ENV', 'dev')}",
    )
    langsmith_endpoint: str = os.getenv("LANGSMITH_ENDPOINT", "")

    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = _env("QDRANT_API_KEY", "")
    qdrant_posts_collection: str = os.getenv(
        "QDRANT_POSTS_COLLECTION",
        os.getenv("RAG_PEER_POSTS_COLLECTION", "peerliv_peer_posts"),
    )
    qdrant_trusted_knowledge_collection: str = os.getenv(
        "QDRANT_TRUSTED_KNOWLEDGE_COLLECTION",
        os.getenv("RAG_TRUSTED_KNOWLEDGE_COLLECTION", "peerliv_trusted_knowledge"),
    )
    qdrant_timeout_seconds: float = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "2.0"))
    # Index writes (bulk upserts, collection setup) take far longer than a search, so they
    # get their own client rather than sharing the 2 second interactive timeout.
    qdrant_indexing_timeout_seconds: float = float(os.getenv("QDRANT_INDEXING_TIMEOUT_SECONDS", "30.0"))
    search_posts_timeout_seconds: float = float(
        os.getenv("SEARCH_POSTS_TIMEOUT_SECONDS", "15.0")
    )
    qdrant_member_profiles_collection: str = os.getenv(
        "QDRANT_MEMBER_PROFILES_COLLECTION",
        "member_profiles",
    )
    qdrant_embedding_batch_size: int = int(os.getenv("QDRANT_EMBEDDING_BATCH_SIZE", "16"))
    # Keep the posts index in step with the PeerLiv API: new, edited and removed posts. The API does
    # not send change events, so without this a new post is not semantically searchable until the
    # index is rebuilt by hand. Each pass embeds only changed posts (content hash), so it is cheap.
    # Opt-in per environment. See app/prototypes/semantic_posts/sync.py.
    post_sync_enabled: bool = os.getenv("POST_SYNC_ENABLED", "false").lower() == "true"
    post_sync_interval_seconds: int = int(os.getenv("POST_SYNC_INTERVAL_SECONDS", "600"))
    # Also sync shortly after the service starts, so one that was scaled to zero catches up.
    post_sync_on_startup: bool = os.getenv("POST_SYNC_ON_STARTUP", "true").lower() != "false"
    use_hybrid_search: bool = os.getenv("USE_HYBRID_SEARCH", "false").lower() == "true"
    default_search_mode: str = os.getenv("DEFAULT_SEARCH_MODE", "qdrant_semantic")
    hybrid_candidate_top_k: int = int(os.getenv("HYBRID_CANDIDATE_TOP_K", "30"))
    hybrid_final_top_k: int = int(os.getenv("HYBRID_FINAL_TOP_K", "5"))
    hybrid_search_rrf_k: int = int(os.getenv("HYBRID_SEARCH_RRF_K", "60"))
    # Hybrid search is off by default and, on the draft golden set (evals/retrieval), does not beat
    # semantic search alone: MRR 0.945 semantic only, 0.945 at 0.10/0.90 and 0.20/0.80, 0.939 at
    # 0.35/0.65 and 0.936 at 0.50/0.50. A heavier keyword share only hurts, so if it is enabled keep
    # the keyword weight small. Re-run the benchmark with --mode hybrid before changing these.
    hybrid_search_keyword_weight: float = float(
        os.getenv("HYBRID_SEARCH_KEYWORD_WEIGHT", "0.20")
    )
    hybrid_search_qdrant_weight: float = float(
        os.getenv("HYBRID_SEARCH_QDRANT_WEIGHT", os.getenv("HYBRID_SEARCH_SEMANTIC_WEIGHT", "0.80"))
    )
    hybrid_search_min_keyword_score: float = float(
        os.getenv("HYBRID_SEARCH_MIN_KEYWORD_SCORE", "0.0")
    )
    semantic_final_top_k: int = int(os.getenv("SEMANTIC_FINAL_TOP_K", "5"))
    # Relevance floor on raw cosine similarity. Qdrant always returns its nearest
    # neighbours, so without a floor an unrelated query still gets results. 0.30 sits
    # above the scores unrelated queries produced in the checked-in comparison report
    # (about 0.22-0.26) and below the top hit of every on-topic query (0.43+). Tune it
    # on a labelled set; 0 disables the gate.
    semantic_min_score: float = float(os.getenv("SEMANTIC_MIN_SCORE", "0.30"))
    # How much the hand-written topic-map score counts next to cosine similarity when ordering
    # results: rank key = cosine + weight * topic score. 0 orders by cosine alone. The topic score
    # is a small integer (a few points per matched term), so a large weight such as 1000 makes it
    # decide the order and use cosine only to break ties, which was the original behaviour.
    # The default 0.01 lets the topic score nudge close calls without overriding similarity. On the
    # 64-case draft golden set (evals/retrieval) MRR was 0.68 at 1000, 0.93 at 0.02, 0.96 at 0.01
    # and 0.98 at 0. Zero scored best on that small set; 0.01 keeps a little topic and community
    # signal in case a larger index needs it. Re-run the benchmark before changing this.
    semantic_topic_rerank_weight: float = float(os.getenv("SEMANTIC_TOPIC_RERANK_WEIGHT", "0.01"))
    # Translate messages written mostly in a non-Latin script (Devanagari, Telugu, Tamil, ...) to
    # English before the workflow runs, with one model call. Without it such questions find nothing
    # (see app/services/query_language.py). Romanised text is never translated. A failure falls back
    # to the original text.
    query_translation_enabled: bool = os.getenv("QUERY_TRANSLATION_ENABLED", "true").lower() != "false"
    # Also embed a short digest of each post's best active replies (never displayed, only used to
    # find the post). Measured on the dev index (44 of 56 posts have replies, 11 queries written
    # about reply-only content): no gain (MRR 0.864 either way) and a slight loss on paraphrase
    # queries (1.000 to 0.988), so it is off. Worth re-testing on a larger index. Turning it on
    # changes every post's embedding text, so rebuild the index afterwards.
    index_post_replies: bool = os.getenv("INDEX_POST_REPLIES", "false").lower() == "true"
    # Before showing posts, ask the PeerLiv API which of them are still visible, so a post that was
    # deleted, removed or unpublished after it was indexed is not quoted back to a member. If the
    # API cannot be reached the results are shown unchanged (a search outage is worse than a
    # briefly stale hit).
    semantic_validate_posts: bool = os.getenv("SEMANTIC_VALIDATE_POSTS", "true").lower() != "false"
    post_visibility_timeout_seconds: float = float(os.getenv("POST_VISIBILITY_TIMEOUT_SECONDS", "2.0"))
    # Ask the chat model to reorder the closest candidates. One extra model call per search. On the
    # draft golden set (evals/retrieval) it raised MRR from 0.945 to 0.966 (mostly on the hard
    # queries) but took the median search from about 0.6 s to 2.4 s, so it is off. Re-run the
    # benchmark with --llm-rerank before enabling it.
    semantic_llm_rerank_enabled: bool = os.getenv("SEMANTIC_LLM_RERANK_ENABLED", "false").lower() == "true"
    semantic_llm_rerank_candidates: int = int(os.getenv("SEMANTIC_LLM_RERANK_CANDIDATES", "8"))
    # Show a post once even if the index holds copies of it (reposts, edited duplicates).
    semantic_dedupe_results: bool = os.getenv("SEMANTIC_DEDUPE_RESULTS", "true").lower() != "false"

    # Every RAG_* setting below is read by the code. Do not add a switch for behaviour
    # that has no implementation behind it. The following is fixed in code on purpose
    # and has no flag: deterministic re-ranking (no LLM reranker), peer posts and
    # approved knowledge kept in separate answer sections, sources and "why matched"
    # shown, a safety note on education answers, retrieval skipped for red flags, only
    # approved knowledge retrieved, and no diagnosis, dosage or lab interpretation. See
    # app/nodes/handlers.py, app/nodes/safety.py and
    # app/prototypes/trusted_knowledge/models.py.
    rag_peer_posts_enabled: bool = os.getenv("RAG_PEER_POSTS_ENABLED", "true").lower() == "true"
    rag_peer_posts_top_k: int = int(os.getenv("RAG_PEER_POSTS_TOP_K", "5"))
    rag_trusted_knowledge_enabled: bool = (
        os.getenv("RAG_TRUSTED_KNOWLEDGE_ENABLED", "true").lower() == "true"
    )
    rag_trusted_knowledge_top_k: int = int(os.getenv("RAG_TRUSTED_KNOWLEDGE_TOP_K", "3"))
    rag_trusted_knowledge_candidate_top_k: int = int(
        os.getenv("RAG_TRUSTED_KNOWLEDGE_CANDIDATE_TOP_K", "20")
    )
    # Relevance floor on cosine similarity for approved knowledge, like SEMANTIC_MIN_SCORE for
    # posts. There is no approved content yet to calibrate it on, so it starts at the same value;
    # re-check it with a labelled set once clinicians have authored articles. 0 disables it.
    rag_trusted_min_score: float = float(os.getenv("RAG_TRUSTED_MIN_SCORE", "0.30"))
    rag_trusted_enforce_refresh_date: bool = (
        os.getenv("RAG_TRUSTED_ENFORCE_REFRESH_DATE", "true").lower() == "true"
    )
    # Operator switch that lowers top-k to cut cost (peer 3, trusted 2).
    rag_hard_budget_exceeded: bool = os.getenv("RAG_HARD_BUDGET_EXCEEDED", "false").lower() == "true"

    semantic_response_cache_enabled: bool = (
        os.getenv("SEMANTIC_RESPONSE_CACHE_ENABLED", "false").lower() == "true"
    )
    qdrant_semantic_cache_collection: str = os.getenv(
        "QDRANT_SEMANTIC_CACHE_COLLECTION",
        "peerliv-semantic-cache",
    )
    semantic_response_cache_threshold: float = float(
        os.getenv("SEMANTIC_RESPONSE_CACHE_THRESHOLD", "0.97")
    )
    semantic_response_cache_ttl_seconds: int = int(
        os.getenv("SEMANTIC_RESPONSE_CACHE_TTL_SECONDS", str(7 * 24 * 60 * 60))
    )
    # Empty means derive the version from the approved content (see trusted_knowledge/kb_version.py),
    # so cached answers are dropped when an article changes. Set it only to pin or force a purge.
    trusted_kb_version: str = os.getenv("TRUSTED_KB_VERSION", "")


settings = Settings()
