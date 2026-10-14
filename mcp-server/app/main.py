import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import settings
from app.fastmcp_compat import build_mcp_app

from app.services.langsmith_tracing import configure_langsmith_environment
from shared.observability import configure_azure_observability, install_fastapi_observability

configure_langsmith_environment(settings)
configure_azure_observability("peerliv-mcp-server")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

from app.server import get_mcp_server

mcp = get_mcp_server()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "PeerLiv MCP server starting env=%s langsmith_project=%s",
        settings.app_env,
        settings.langsmith_project,
    )
    yield
    logger.info("PeerLiv MCP server shutting down")


app = FastAPI(title="PeerLiv MCP Server", lifespan=lifespan)
install_fastapi_observability(app, "peerliv-mcp-server")


@app.get("/v1/health")
async def health() -> dict:
    return {
        "status":  "ok",
        "service": "peerliv-mcp-server",
        "env":     settings.app_env,
    }


# Agents connect to: https://mcp-server-url/mcp
mcp_app = build_mcp_app(mcp)
app.mount("/mcp", mcp_app)
