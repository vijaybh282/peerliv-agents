import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import settings

os.environ["LANGSMITH_TRACING"]    = settings.langsmith_tracing
os.environ["LANGCHAIN_TRACING_V2"] = settings.langsmith_tracing
if settings.langsmith_api_key:
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
if settings.langsmith_project:
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

from app.server import get_mcp_server

mcp = get_mcp_server()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("PeerLiv MCP server starting env=%s", settings.app_env)
    yield
    logger.info("PeerLiv MCP server shutting down")


app = FastAPI(title="PeerLiv MCP Server", lifespan=lifespan)


@app.get("/v1/health")
async def health() -> dict:
    return {
        "status":  "ok",
        "service": "peerliv-mcp-server",
        "env":     settings.app_env,
    }


# Agents connect to: https://mcp-server-url/mcp
mcp_app = mcp.http_app(transport="sse")
app.mount("/mcp", mcp_app)
