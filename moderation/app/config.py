import os

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

load_dotenv()


class Settings:
    # ── Core ──────────────────────────────────────────────────────────────────
    app_env:                    str   = os.getenv("APP_ENV", "dev")
    service_token:              str   = os.getenv("SERVICE_TOKEN", "")
    mcp_server_url:             str   = os.getenv("MCP_SERVER_URL", "http://localhost:8003/mcp")
    mcp_service_token:          str   = os.getenv("MCP_SERVICE_TOKEN", "")
    mcp_verify_ssl:             bool  = os.getenv("MCP_VERIFY_SSL", "false").lower() == "true"
    peerliv_internal_api_token: str   = os.getenv("PEERLIV_INTERNAL_API_TOKEN", "")
    peerliv_api_base:           str   = os.getenv("PEERLIV_API_BASE", "https://localhost:7025")

    # ── Anthropic (Claude — used by ModerationAgent fallback) ─────────────────
    anthropic_api_key:  str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model:    str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

    # ── Azure OpenAI ──────────────────────────────────────────────────────────
    azure_openai_endpoint:    str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_openai_api_key:     str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_openai_deployment:  str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    azure_openai_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

    # ── Azure Content Safety ──────────────────────────────────────────────────
    azure_content_safety_endpoint: str = os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT", "")
    azure_content_safety_key:      str = os.getenv("AZURE_CONTENT_SAFETY_KEY", "")

    # ── LangSmith ─────────────────────────────────────────────────────────────
    langsmith_tracing:  str = os.getenv("LANGSMITH_TRACING", "true")
    langsmith_api_key:  str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project:  str = os.getenv(
        "LANGSMITH_PROJECT",
        f"peerliv-moderation-agent-{os.getenv('APP_ENV', 'dev')}",
    )
    langsmith_endpoint: str = os.getenv(
        "LANGSMITH_ENDPOINT",
        "https://api.smith.langchain.com"   # explicit default — not empty string
    )

    # ── Agent behaviour ───────────────────────────────────────────────────────
    fallback_to_direct_claude: bool = (
        os.getenv("FALLBACK_TO_DIRECT_CLAUDE", "true").lower() == "true"
    )
    request_timeout_seconds: float = float(
        os.getenv("REQUEST_TIMEOUT_SECONDS", "15")
    )
    verify_ssl: bool = (
        os.getenv("VERIFY_SSL", "false").strip().lower() == "true"
    )


settings = Settings()
