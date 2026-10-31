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
    azure_openai_deployment: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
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
    azure_openai_embedding_batch_size: int = int(
        os.getenv("AZURE_OPENAI_EMBEDDING_BATCH_SIZE", "16")
    )

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    qdrant_member_profiles_collection: str = os.getenv(
        "QDRANT_MEMBER_PROFILES_COLLECTION",
        "peerliv_member_profiles",
    )
    qdrant_timeout_seconds: float = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "5.0"))
    qdrant_indexing_timeout_seconds: float = float(
        os.getenv("QDRANT_INDEXING_TIMEOUT_SECONDS", "30.0")
    )
    qdrant_member_match_score_threshold: float = float(
        os.getenv("QDRANT_MEMBER_MATCH_SCORE_THRESHOLD", "0.30")
    )
    qdrant_member_candidate_limit: int = int(
        os.getenv("QDRANT_MEMBER_CANDIDATE_LIMIT", "10")
    )
    engagement_unanswered_hours_old: int = int(
        os.getenv("ENGAGEMENT_UNANSWERED_HOURS_OLD", "48")
    )
    engagement_unanswered_post_limit: int = int(
        os.getenv("ENGAGEMENT_UNANSWERED_POST_LIMIT", "20")
    )

    langsmith_tracing: str = os.getenv("LANGSMITH_TRACING", "true")
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv(
        "LANGSMITH_PROJECT",
        f"peerliv-engagement-agent-{os.getenv('APP_ENV', 'dev')}",
    )
    langsmith_endpoint: str = os.getenv(
        "LANGSMITH_ENDPOINT",
        "https://api.smith.langchain.com",
    )


settings = Settings()
