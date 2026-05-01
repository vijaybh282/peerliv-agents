import os


def configure_langsmith_environment(settings) -> None:
    tracing_enabled = str(settings.langsmith_tracing).lower() == "true"
    os.environ["LANGSMITH_TRACING"] = "true" if tracing_enabled else "false"

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    if settings.langsmith_project:
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
