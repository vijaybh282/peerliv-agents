import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv() -> bool:
        return False


load_dotenv()


class Settings:
    app_env: str = os.getenv("APP_ENV", "dev")
    service_token: str = os.getenv("SERVICE_TOKEN", "")
    mcp_server_url: str = os.getenv("MCP_SERVER_URL", "http://localhost:8003/mcp")
    mcp_service_token: str = os.getenv("MCP_SERVICE_TOKEN", "")
    mcp_verify_ssl: bool = os.getenv("MCP_VERIFY_SSL", "true").lower() != "false"
    peerliv_internal_api_token: str = os.getenv("PEERLIV_INTERNAL_API_TOKEN", "")
    peerliv_api_base: str = os.getenv("PEERLIV_API_BASE", "https://localhost:7025")
    # Calls to the .NET API carry PEERLIV_INTERNAL_API_TOKEN, so TLS is verified by default.
    # Set INTERNAL_API_VERIFY_SSL=false only for a local API using a self-signed dev certificate.
    internal_api_verify_ssl: bool = os.getenv("INTERNAL_API_VERIFY_SSL", "true").lower() != "false"

    azure_openai_endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_openai_api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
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

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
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
    incremental_post_indexer_enabled: bool = (
        os.getenv("INCREMENTAL_POST_INDEXER_ENABLED", "false").lower() == "true"
    )
    incremental_post_indexer_interval_seconds: int = int(
        os.getenv("INCREMENTAL_POST_INDEXER_INTERVAL_SECONDS", "600")
    )
    incremental_post_indexer_batch_size: int = int(
        os.getenv("INCREMENTAL_POST_INDEXER_BATCH_SIZE", "50")
    )
    use_hybrid_search: bool = os.getenv("USE_HYBRID_SEARCH", "false").lower() == "true"
    default_search_mode: str = os.getenv("DEFAULT_SEARCH_MODE", "qdrant_semantic")
    hybrid_candidate_top_k: int = int(os.getenv("HYBRID_CANDIDATE_TOP_K", "30"))
    hybrid_final_top_k: int = int(os.getenv("HYBRID_FINAL_TOP_K", "5"))
    hybrid_search_rrf_k: int = int(os.getenv("HYBRID_SEARCH_RRF_K", "60"))
    hybrid_search_keyword_weight: float = float(
        os.getenv("HYBRID_SEARCH_KEYWORD_WEIGHT", "0.35")
    )
    hybrid_search_qdrant_weight: float = float(
        os.getenv("HYBRID_SEARCH_QDRANT_WEIGHT", os.getenv("HYBRID_SEARCH_SEMANTIC_WEIGHT", "0.65"))
    )
    hybrid_search_min_keyword_score: float = float(
        os.getenv("HYBRID_SEARCH_MIN_KEYWORD_SCORE", "0.0")
    )
    semantic_candidate_top_k: int = int(os.getenv("SEMANTIC_CANDIDATE_TOP_K", "20"))
    semantic_final_top_k: int = int(os.getenv("SEMANTIC_FINAL_TOP_K", "5"))
    # Relevance floor on raw cosine similarity. Qdrant always returns its nearest
    # neighbours, so without a floor an unrelated query still gets results. 0.30 sits
    # above the scores unrelated queries produced in the checked-in comparison report
    # (about 0.22-0.26) and below the top hit of every on-topic query (0.43+). Tune it
    # on a labelled set; 0 disables the gate.
    semantic_min_score: float = float(os.getenv("SEMANTIC_MIN_SCORE", "0.30"))

    rag_mode_default: str = os.getenv("RAG_MODE_DEFAULT", "dual_trusted_peer")
    rag_peer_posts_enabled: bool = os.getenv("RAG_PEER_POSTS_ENABLED", "true").lower() == "true"
    rag_peer_posts_top_k: int = int(os.getenv("RAG_PEER_POSTS_TOP_K", "5"))
    rag_peer_posts_candidate_top_k: int = int(os.getenv("RAG_PEER_POSTS_CANDIDATE_TOP_K", "20"))
    rag_trusted_knowledge_enabled: bool = (
        os.getenv("RAG_TRUSTED_KNOWLEDGE_ENABLED", "true").lower() == "true"
    )
    rag_trusted_knowledge_top_k: int = int(os.getenv("RAG_TRUSTED_KNOWLEDGE_TOP_K", "3"))
    rag_trusted_knowledge_candidate_top_k: int = int(
        os.getenv("RAG_TRUSTED_KNOWLEDGE_CANDIDATE_TOP_K", "20")
    )
    rag_trusted_require_approved_review: bool = (
        os.getenv("RAG_TRUSTED_REQUIRE_APPROVED_REVIEW", "true").lower() == "true"
    )
    rag_trusted_enforce_refresh_date: bool = (
        os.getenv("RAG_TRUSTED_ENFORCE_REFRESH_DATE", "true").lower() == "true"
    )
    rag_reranking_mode: str = os.getenv("RAG_RERANKING_MODE", "deterministic")
    rag_enable_llm_reranker: bool = os.getenv("RAG_ENABLE_LLM_RERANKER", "false").lower() == "true"
    rag_separate_peer_and_trusted_sections: bool = (
        os.getenv("RAG_SEPARATE_PEER_AND_TRUSTED_SECTIONS", "true").lower() == "true"
    )
    rag_show_sources: bool = os.getenv("RAG_SHOW_SOURCES", "true").lower() == "true"
    rag_show_why_matched: bool = os.getenv("RAG_SHOW_WHY_MATCHED", "true").lower() == "true"
    rag_include_safety_note: bool = os.getenv("RAG_INCLUDE_SAFETY_NOTE", "true").lower() == "true"
    rag_skip_retrieval_on_red_flag: bool = (
        os.getenv("RAG_SKIP_RETRIEVAL_ON_RED_FLAG", "true").lower() == "true"
    )
    rag_prohibit_diagnosis: bool = os.getenv("RAG_PROHIBIT_DIAGNOSIS", "true").lower() == "true"
    rag_prohibit_dosage_advice: bool = (
        os.getenv("RAG_PROHIBIT_DOSAGE_ADVICE", "true").lower() == "true"
    )
    rag_prohibit_personal_lab_interpretation: bool = (
        os.getenv("RAG_PROHIBIT_PERSONAL_LAB_INTERPRETATION", "true").lower() == "true"
    )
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
    trusted_kb_version: str = os.getenv("TRUSTED_KB_VERSION", "dev")


settings = Settings()
