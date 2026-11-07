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
    mcp_verify_ssl:             bool  = os.getenv("MCP_VERIFY_SSL", "true").lower() != "false"
    peerliv_internal_api_token: str   = os.getenv("PEERLIV_INTERNAL_API_TOKEN", "")
    peerliv_api_base:           str   = os.getenv("PEERLIV_API_BASE", "https://localhost:7025")

    # ── Azure OpenAI ──────────────────────────────────────────────────────────
    azure_openai_endpoint:    str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_openai_api_key:     str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_openai_deployment:  str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
    azure_openai_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

    # ── Azure Content Safety ──────────────────────────────────────────────────
    azure_content_safety_endpoint: str = os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT", "")
    azure_content_safety_key:      str = os.getenv("AZURE_CONTENT_SAFETY_KEY", "")
    # Prompt Shields (same resource as above) reads each post for prompt-injection attacks before it can
    # be approved. A flagged post goes to a person. If the service cannot answer, a post that would have
    # been approved goes to a person too (approving is the risky direction). Off by default.
    prompt_shields_enabled:         bool  = os.getenv("PROMPT_SHIELDS_ENABLED", "false").lower() == "true"
    prompt_shields_timeout_seconds: float = float(os.getenv("PROMPT_SHIELDS_TIMEOUT_SECONDS", "5"))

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
    request_timeout_seconds: float = float(
        os.getenv("REQUEST_TIMEOUT_SECONDS", "15")
    )
    verify_ssl: bool = (
        os.getenv("VERIFY_SSL", "false").strip().lower() == "true"
    )


settings = Settings()
