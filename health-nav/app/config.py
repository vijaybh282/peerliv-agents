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
    mcp_verify_ssl: bool = os.getenv("MCP_VERIFY_SSL", "false").lower() == "true"
    peerliv_internal_api_token: str = os.getenv("PEERLIV_INTERNAL_API_TOKEN", "")
    peerliv_api_base: str = os.getenv("PEERLIV_API_BASE", "https://localhost:7025")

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
        "peerliv_posts_semantic_dev",
    )
    qdrant_timeout_seconds: float = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "2.0"))
    search_posts_timeout_seconds: float = float(
        os.getenv("SEARCH_POSTS_TIMEOUT_SECONDS", "15.0")
    )
    qdrant_member_profiles_collection: str = os.getenv(
        "QDRANT_MEMBER_PROFILES_COLLECTION",
        "member_profiles",
    )
    qdrant_embedding_batch_size: int = int(os.getenv("QDRANT_EMBEDDING_BATCH_SIZE", "16"))
    use_hybrid_search: bool = os.getenv("USE_HYBRID_SEARCH", "false").lower() == "true"
    hybrid_search_qdrant_weight: float = float(
        os.getenv("HYBRID_SEARCH_QDRANT_WEIGHT", "1.0")
    )


settings = Settings()
