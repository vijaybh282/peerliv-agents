from pydantic_settings import BaseSettings, SettingsConfigDict


class PeerLivBaseSettings(BaseSettings):
    app_env: str = "dev"
    peerliv_api_base: str = "http://localhost:7025"
    peerliv_internal_api_token: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    azure_openai_api_version: str = "2024-02-01"
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_endpoint: str = ""
    langsmith_project: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="allow")
