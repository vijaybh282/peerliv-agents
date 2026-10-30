import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    app_env:                    str = os.getenv("APP_ENV", "dev")
    peerliv_api_base:           str = os.getenv("PEERLIV_API_BASE", "https://localhost:7025")
    peerliv_internal_api_token: str = os.getenv("PEERLIV_INTERNAL_API_TOKEN", "")
    health_nav_api_base:        str = os.getenv("HEALTH_NAV_API_BASE", "http://localhost:8001")
    # Calls to the .NET API and health-nav carry service tokens, so TLS is verified by default.
    # Set INTERNAL_API_VERIFY_SSL=false only for a local API using a self-signed dev certificate.
    internal_api_verify_ssl:    bool = os.getenv("INTERNAL_API_VERIFY_SSL", "true").lower() != "false"


    # Per-agent service tokens — each agent has its own token
    health_nav_token:  str = os.getenv("HEALTH_NAV_SERVICE_TOKEN", "")
    moderation_token:  str = os.getenv("MODERATION_SERVICE_TOKEN", "")
    engagement_token:  str = os.getenv("ENGAGEMENT_SERVICE_TOKEN", "")

    # Qdrant — used for tenant-aware community validation
    qdrant_url:     str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")

    # LangSmith
    langsmith_tracing: str = os.getenv("LANGSMITH_TRACING", "false")
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv(
        "LANGSMITH_PROJECT",
        f"peerliv-mcp-server-{os.getenv('APP_ENV', 'dev')}",
    )
    langsmith_endpoint: str = os.getenv("LANGSMITH_ENDPOINT", "")


settings = Settings()
