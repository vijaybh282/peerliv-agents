"""Authoring path for trusted knowledge: read a reviewer's file, validate it, send it to the API.

Reviewers write chunks in a CSV or JSON file. ``validate_file`` checks every row with the
same rules the indexer applies (``TrustedKnowledgeChunk.prohibited_reasons`` and
``CATEGORY_BEHAVIOR``), so a chunk that passes here will not later block an index batch.
The API then stores rows as drafts. Approval is a separate, named step (``review_chunk``).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.config import settings
from app.prototypes.trusted_knowledge.models import CATEGORY_BEHAVIOR, TrustedKnowledgeChunk

# Keep in step with MaxChunkTextLength in TrustedKnowledgeRules.cs. The embedding text is
# capped at 6000 characters and carries a header, so the chunk itself must stay below this.
MAX_CHUNK_TEXT_LENGTH = 5500
MAX_BATCH_SIZE = 100  # the API accepts up to 200 per request
KNOWLEDGE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{2,118}$")

COLUMNS = (
    "knowledge_id",
    "condition",
    "category",
    "title",
    "chunk_text",
    "source_name",
    "source_url",
    "source_published_at_utc",
    "source_license_notes",
)
REQUIRED_COLUMNS = COLUMNS[:7]
OPTIONAL_COLUMNS = COLUMNS[7:]

# Database column widths. Keep in step with AppDbContext and TrustedKnowledgeRules.cs.
FIELD_LIMITS = {
    "condition": 120,
    "title": 240,
    "source_name": 160,
    "source_url": 600,
    "source_license_notes": 600,
}

_CAMEL_TO_SNAKE = {
    "knowledgeId": "knowledge_id",
    "chunkText": "chunk_text",
    "sourceName": "source_name",
    "sourceUrl": "source_url",
    "sourcePublishedAtUtc": "source_published_at_utc",
    "sourceLicenseNotes": "source_license_notes",
}

REVIEW_DECISIONS = ("approve", "reject", "deprecate")


# ── Reading files ────────────────────────────────────────────────────────────────────────


@dataclass
class SourceRow:
    number: int  # 1-based position among the data rows
    values: dict[str, str]


@dataclass
class LoadedFile:
    rows: list[SourceRow] = field(default_factory=list)
    file_errors: list[str] = field(default_factory=list)


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _normalise_key(key: Any) -> str:
    text = _clean(key).lstrip("﻿")
    if text in _CAMEL_TO_SNAKE:
        return _CAMEL_TO_SNAKE[text]
    return re.sub(r"[\s-]+", "_", text).lower()


def load_rows(path: str | Path) -> LoadedFile:
    """Read a .csv or .json file into rows keyed by snake_case column name."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        raw_rows = _read_csv(file_path)
    elif suffix == ".json":
        raw_rows = _read_json(file_path)
    else:
        return LoadedFile(file_errors=[f"unsupported_file_type:{suffix or 'none'} (use .csv or .json)"])

    loaded = LoadedFile()
    unknown: set[str] = set()
    for raw in raw_rows:
        values = {_normalise_key(key): _clean(value) for key, value in raw.items() if key is not None}
        if not any(values.values()):
            continue  # blank spreadsheet line
        unknown.update(key for key in values if key not in COLUMNS)
        loaded.rows.append(SourceRow(number=len(loaded.rows) + 1, values=values))

    if unknown:
        loaded.file_errors.append(
            "unknown_columns:" + ",".join(sorted(unknown)) + " - remove them. Review status is never "
            "set by an import; approve chunks with the review command."
        )
    if not loaded.rows and not loaded.file_errors:
        loaded.file_errors.append("no_rows_found")
    return loaded


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("JSON must be a list of objects, or an object with an 'items' list.")
    return items


# ── Validating ───────────────────────────────────────────────────────────────────────────


def _parse_published(value: str) -> str | None:
    """Return the date as UTC ISO text, or raise ValueError."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_values(values: dict[str, str]) -> list[str]:
    """Return error codes for one row. An empty list means the row is importable."""
    errors: list[str] = []

    for name in REQUIRED_COLUMNS:
        if name == "category":
            continue  # reported as unsupported_category below
        if not values.get(name):
            errors.append(f"missing_{name}")

    knowledge_id = values.get("knowledge_id", "")
    if knowledge_id and not KNOWLEDGE_ID_PATTERN.match(knowledge_id):
        errors.append("invalid_knowledge_id")

    if values.get("category", "") not in CATEGORY_BEHAVIOR:
        errors.append("unsupported_category")

    for name, limit in FIELD_LIMITS.items():
        if len(values.get(name, "")) > limit:
            errors.append(f"{name}_too_long")
    if len(values.get("chunk_text", "")) > MAX_CHUNK_TEXT_LENGTH:
        errors.append("chunk_text_too_long")

    source_url = values.get("source_url", "")
    if source_url:
        parsed = httpx.URL(source_url) if _is_url(source_url) else None
        if parsed is None or parsed.scheme not in ("http", "https") or not parsed.host:
            errors.append("invalid_source_url")

    published = values.get("source_published_at_utc", "")
    if published:
        try:
            _parse_published(published)
        except ValueError:
            errors.append("invalid_source_published_at_utc")

    # The indexer's own rule, so there is one definition of "prohibited" on the Python side.
    chunk = TrustedKnowledgeChunk.from_api(
        {
            "knowledgeId": knowledge_id,
            "title": values.get("title", ""),
            "chunkText": values.get("chunk_text", ""),
            "category": values.get("category", ""),
        }
    )
    errors.extend(chunk.prohibited_reasons)
    return errors


def _is_url(text: str) -> bool:
    try:
        httpx.URL(text)
        return True
    except Exception:
        return False


def to_api_item(values: dict[str, str]) -> dict[str, Any]:
    published = values.get("source_published_at_utc", "")
    return {
        "knowledgeId": values["knowledge_id"],
        "condition": values["condition"],
        "category": values["category"],
        "title": values["title"],
        "chunkText": values["chunk_text"],
        "sourceName": values["source_name"],
        "sourceUrl": values["source_url"],
        "sourcePublishedAtUtc": _parse_published(published) if published else None,
        "sourceLicenseNotes": values.get("source_license_notes") or None,
    }


@dataclass
class RowReport:
    number: int
    knowledge_id: str
    errors: list[str]


@dataclass
class ValidationReport:
    file_errors: list[str]
    rows: list[RowReport]
    items: list[dict[str, Any]]  # API-shaped, valid rows only

    @property
    def ok(self) -> bool:
        return not self.file_errors and all(not row.errors for row in self.rows)

    @property
    def error_count(self) -> int:
        return sum(1 for row in self.rows if row.errors)


def validate_file(path: str | Path) -> ValidationReport:
    loaded = load_rows(path)
    rows: list[RowReport] = []
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    for source in loaded.rows:
        errors = validate_values(source.values)
        knowledge_id = source.values.get("knowledge_id", "")
        if knowledge_id:
            if knowledge_id in seen:
                errors.append("duplicate_knowledge_id_in_file")
            seen.add(knowledge_id)
        rows.append(RowReport(source.number, knowledge_id, errors))
        if not errors:
            items.append(to_api_item(source.values))

    return ValidationReport(file_errors=loaded.file_errors, rows=rows, items=items)


def build_batches(items: list[dict[str, Any]], size: int = MAX_BATCH_SIZE) -> list[list[dict[str, Any]]]:
    if size < 1:
        raise ValueError("batch size must be at least 1")
    return [items[start : start + size] for start in range(0, len(items), size)]


# ── Talking to the API ───────────────────────────────────────────────────────────────────

_BASE_PATH = "/api/internal/ai/trusted-knowledge"


def make_client(
    api_base: str | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=(api_base or settings.peerliv_api_base).rstrip("/"),
        headers={"x-service-token": settings.peerliv_internal_api_token},
        timeout=60.0,
        verify=settings.internal_api_verify_ssl,
        transport=transport,
    )


class ApiError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.errors = errors or []


def _raise_for(response: httpx.Response) -> None:
    if response.is_success:
        return
    detail: Any = None
    try:
        detail = response.json()
    except ValueError:
        pass
    message = detail.get("error") if isinstance(detail, dict) else None
    errors = detail.get("errors") if isinstance(detail, dict) and isinstance(detail.get("errors"), list) else []
    hints = {
        401: " Check PEERLIV_INTERNAL_API_TOKEN against the API's InternalAi:ServiceToken.",
        404: " If this is the endpoint rather than the chunk, the API is too old to have the trusted knowledge routes.",
    }
    raise ApiError(
        f"API returned HTTP {response.status_code}: {message or response.text[:200] or 'no detail'}."
        f"{hints.get(response.status_code, '')}",
        status=response.status_code,
        errors=errors,
    )


async def import_chunks(
    client: httpx.AsyncClient,
    items: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Send items in batches and merge the per-batch results, keeping input order."""
    merged: dict[str, Any] = {
        "created": 0,
        "updated": 0,
        "unchanged": 0,
        "rejected": 0,
        "dryRun": dry_run,
        "rows": [],
    }
    for batch in build_batches(items):
        response = await client.post(f"{_BASE_PATH}/import", json={"items": batch, "dryRun": dry_run})
        _raise_for(response)
        data = response.json()
        for key in ("created", "updated", "unchanged", "rejected"):
            merged[key] += int(data.get(key, 0))
        merged["rows"].extend(data.get("rows", []))
    return merged


async def review_chunk(
    client: httpx.AsyncClient,
    knowledge_id: str,
    decision: str,
    reviewer: str,
    *,
    refresh_in_days: int | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(REVIEW_DECISIONS)}")
    body: dict[str, Any] = {"knowledgeId": knowledge_id, "decision": decision, "reviewer": reviewer}
    if refresh_in_days is not None:
        body["refreshInDays"] = refresh_in_days
    if notes:
        body["notes"] = notes
    response = await client.post(f"{_BASE_PATH}/review", json=body)
    _raise_for(response)
    return response.json()


async def list_chunks(
    client: httpx.AsyncClient,
    status: str = "draft",
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Page through chunks with the given status."""
    items: list[dict[str, Any]] = []
    offset = 0
    while True:
        response = await client.get(_BASE_PATH, params={"status": status, "limit": limit, "offset": offset})
        _raise_for(response)
        data = response.json()
        page = data.get("items", [])
        items.extend(page)
        if not data.get("nextCursor") or not page:
            return items
        offset += len(page)
