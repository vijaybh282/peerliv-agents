"""Say what an indexing run is pointed at, and ask before it writes.

A full index writes to Qdrant using posts read from the PeerLiv API and vectors made by Azure OpenAI. Each
of those comes from a setting, and a setting that was not exported in the terminal falls back to whatever
the local ``.env`` file holds (``load_dotenv`` never overrides a variable that is already set). A run meant
for production can therefore quietly read dev posts, or write to the dev cluster, because one variable was
forgotten. Printing the target before anything happens, and asking for a yes, makes that visible.

Only host names and names are shown. No key, token or URL path is ever printed.
"""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import urlparse

from app.config import settings


def _host(url: str) -> str:
    """The host (and port) of a URL, without scheme, credentials, path or query."""
    text = (url or "").strip()
    if not text:
        return "(not set)"
    parsed = urlparse(text if "://" in text else f"//{text}")
    host = parsed.hostname or text
    return f"{host}:{parsed.port}" if parsed.port else host


def describe_target() -> dict[str, str]:
    """What an indexing run would read from and write to, as printable text."""
    return {
        "environment (APP_ENV)": settings.app_env or "(not set)",
        "reads posts from (PEERLIV_API_BASE)": _host(settings.peerliv_api_base),
        "writes to Qdrant (QDRANT_URL)": _host(settings.qdrant_url),
        "collection name (QDRANT_POSTS_COLLECTION)": settings.qdrant_posts_collection,
        "embedding deployment": settings.azure_openai_embedding_deployment or "(not set)",
        "embedding model": settings.azure_openai_embedding_model or "(not set)",
        "embedding dimensions": settings.azure_openai_embedding_dimensions or "(model default)",
        "embedding service": _host(settings.azure_openai_endpoint),
    }


def format_target(target: dict[str, str] | None = None) -> str:
    rows = target if target is not None else describe_target()
    width = max(len(name) for name in rows)
    lines = ["Target of this run:"]
    lines.extend(f"  {name.ljust(width)}  {value}" for name, value in rows.items())
    return "\n".join(lines)


def confirmed(
    *,
    assume_yes: bool,
    interactive: bool,
    ask: Callable[[str], str] = input,
) -> bool:
    """Whether a write may go ahead. ``--yes`` skips the question; with no terminal to ask, the answer is
    no, so an unattended run never writes without being told to."""
    if assume_yes:
        return True
    if not interactive:
        return False
    return ask("Type 'yes' to continue: ").strip().lower() == "yes"
