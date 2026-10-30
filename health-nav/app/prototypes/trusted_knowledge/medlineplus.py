"""Turn MedlinePlus health-topic summaries into draft trusted knowledge rows.

MedlinePlus (US National Library of Medicine) publishes every health topic in one XML file and
declares the health-topic summaries public domain, so they can be stored and reused with attribution.
This module reads that file and writes rows in the format ``trusted_knowledge.py`` already imports.
It does NOT publish anything: the API stores imports as drafts, and a named clinician approves each
one before it can reach the assistant.

Boundaries that matter:

* Health-topic summaries only. MedlinePlus also carries the A.D.A.M. encyclopedia and ASHP drug
  monographs, which are copyrighted by third parties and may not be ingested. They are not read here.
* The text is used as MedlinePlus wrote it. Nothing is reworded to get past the content rules: a topic
  that trips them (dosage, diagnosis wording and the like) is left out whole and reported, and a
  clinician decides what to do with it.
* A topic is all or nothing. If any part of a long topic is rejected, none of it is imported, so the
  assistant never holds half of an article.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

import httpx

from app.prototypes.trusted_knowledge.importer import MAX_CHUNK_TEXT_LENGTH, validate_values
from app.prototypes.trusted_knowledge.models import PROHIBITED_CONTENT_PATTERNS

INDEX_URL = "https://medlineplus.gov/xml.html"
FILE_URL = "https://medlineplus.gov/xml/mplus_topics_{date}.xml"
_FILE_PATTERN = re.compile(r"mplus_topics_(\d{4}-\d{2}-\d{2})\.xml")

SOURCE_NAME = "MedlinePlus (U.S. National Library of Medicine)"
DEFAULT_CATEGORY = "condition_basic"
ID_PREFIX = "medlineplus"
# A part must stay well below the importer's limit so that the title suffix never tips it over.
PART_LIMIT = MAX_CHUNK_TEXT_LENGTH - 200

_LICENSE_NOTES = (
    "Public domain (U.S. government work). Courtesy of MedlinePlus from the National Library of Medicine. "
    "Health topic summary only; excludes A.D.A.M. and ASHP content. Taken from {file} ({fetched})."
)


# ── Reading the MedlinePlus file ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Topic:
    topic_id: str
    title: str
    url: str
    summary_html: str
    groups: tuple[str, ...] = ()


def parse_topics(source: str | Path | bytes) -> list[Topic]:
    """English health topics from a MedlinePlus ``mplus_topics_*.xml`` file (path or bytes)."""
    parser_input: Any = source
    if isinstance(source, bytes):
        import io

        parser_input = io.BytesIO(source)

    topics: list[Topic] = []
    for _, element in ET.iterparse(parser_input, events=("end",)):
        if element.tag != "health-topic":
            continue
        if element.get("language") == "English":
            topics.append(
                Topic(
                    topic_id=element.get("id", ""),
                    title=(element.get("title") or "").strip(),
                    url=(element.get("url") or "").strip(),
                    summary_html=element.findtext("full-summary") or "",
                    groups=tuple((group.text or "").strip() for group in element.findall("group")),
                )
            )
        element.clear()  # the file is about 30 MB; do not keep every record in memory
    return topics


class _SummaryText(HTMLParser):
    """Plain text from a summary: paragraphs, bullet items, no markup or links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._current: list[str] = []
        self._bullet = False

    def _flush(self) -> None:
        text = " ".join("".join(self._current).split())
        if text:
            self.blocks.append(("- " if self._bullet else "") + text)
        self._current = []
        self._bullet = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "ul", "ol", "h2", "h3", "h4", "br"}:
            self._flush()
        elif tag == "li":
            self._flush()
            self._bullet = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "li", "ul", "ol", "h2", "h3", "h4"}:
            self._flush()

    def handle_data(self, data: str) -> None:
        self._current.append(data)

    def result(self) -> list[str]:
        self._flush()
        return list(self.blocks)


def summary_to_text(summary_html: str) -> str:
    """The summary as plain text. MedlinePlus ends a summary with an 'NIH: <institute>' credit line;
    that is dropped here because the source is recorded in the row's own source fields."""
    parser = _SummaryText()
    parser.feed(summary_html)
    parser.close()
    blocks = parser.result()
    if blocks and re.match(r"^NIH:\s", blocks[-1]):
        blocks = blocks[:-1]

    out = ""
    for index, block in enumerate(blocks):
        if index:
            # Items of one bullet list stay together; everything else is a separate paragraph.
            both_bullets = block.startswith("- ") and blocks[index - 1].startswith("- ")
            out += "\n" if both_bullets else "\n\n"
        out += block
    return out


def split_into_parts(text: str, limit: int = PART_LIMIT) -> list[str]:
    """Split on paragraph boundaries into parts no longer than ``limit``; a single paragraph that is
    itself too long is split on sentence ends."""
    if len(text) <= limit:
        return [text] if text else []

    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        if len(paragraph) <= limit:
            pieces.append(paragraph)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if current and len(current) + 1 + len(sentence) > limit:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    parts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > limit:
            parts.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}".strip()
    if current:
        parts.append(current)
    return parts


# ── Choosing topics ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PresetTopic:
    topic_id: str
    title: str  # the title this id had when the list was written; used to notice renames
    condition: str
    community: str = ""


def load_preset(path: str | Path) -> list[PresetTopic]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    entries = data.get("topics") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("The topic list must be a list, or an object with a 'topics' list.")
    topics: list[PresetTopic] = []
    seen: set[str] = set()
    for entry in entries:
        topic_id = str(entry.get("id", "")).strip()
        condition = str(entry.get("condition", "")).strip()
        if not topic_id or not condition:
            raise ValueError(f"Every topic needs an 'id' and a 'condition': {entry!r}")
        if topic_id in seen:
            raise ValueError(f"Topic id {topic_id} is listed twice.")
        seen.add(topic_id)
        topics.append(
            PresetTopic(
                topic_id=topic_id,
                title=str(entry.get("title", "")).strip(),
                condition=condition,
                community=str(entry.get("community", "")).strip(),
            )
        )
    return topics


# ── Building rows ────────────────────────────────────────────────────────────────────────


def explain_prohibited(title: str, text: str, *, limit: int = 3, window: int = 50) -> list[dict[str, str]]:
    """Where the content rules match, so a clinician can judge whether a rule is doing its job.

    Read-only: it uses the very patterns the importer and indexer enforce and changes nothing. Returns
    up to ``limit`` matches (one per rule), each with the rule's text and the surrounding words."""
    content = f"{title}\n{text}"
    found: list[dict[str, str]] = []
    for pattern in PROHIBITED_CONTENT_PATTERNS:
        match = pattern.search(content)
        if not match:
            continue
        start = max(0, match.start() - window)
        end = min(len(content), match.start() + window)
        context = " ".join(content[start:end].split())
        found.append({"rule": pattern.pattern, "context": context})
        if len(found) >= limit:
            break
    return found


@dataclass
class BuildResult:
    rows: list[dict[str, str]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)  # whole topics left out, with reasons
    not_found: list[str] = field(default_factory=list)
    renamed: list[str] = field(default_factory=list)  # warnings only; the topic is still imported
    imported_topics: int = 0


def knowledge_id(topic_id: str, part: int) -> str:
    return f"{ID_PREFIX}.{topic_id}" if part == 1 else f"{ID_PREFIX}.{topic_id}.p{part}"


def build_rows(
    topics: list[Topic],
    preset: list[PresetTopic],
    *,
    source_file: str,
    fetched: str,
    category: str = DEFAULT_CATEGORY,
    check: Callable[[dict[str, str]], list[str]] = validate_values,
) -> BuildResult:
    """Rows for the preset's topics, in preset order. ``check`` is the content rule set (the same one
    the importer applies); a topic whose rows fail it is left out entirely."""
    by_id = {topic.topic_id: topic for topic in topics}
    result = BuildResult()
    notes = _LICENSE_NOTES.format(file=source_file, fetched=fetched)

    for wanted in preset:
        topic = by_id.get(wanted.topic_id)
        if topic is None:
            result.not_found.append(f"{wanted.topic_id} ({wanted.title or 'untitled'})")
            continue
        if wanted.title and wanted.title != topic.title:
            result.renamed.append(f"{wanted.topic_id}: '{wanted.title}' is now '{topic.title}'")

        text = summary_to_text(topic.summary_html)
        parts = split_into_parts(text)
        if not parts:
            result.rejected.append({"topicId": topic.topic_id, "title": topic.title, "errors": ["empty_summary"]})
            continue

        topic_rows: list[dict[str, str]] = []
        errors: list[str] = []
        matches: list[dict[str, str]] = []
        for number, part in enumerate(parts, start=1):
            title = topic.title if len(parts) == 1 else f"{topic.title} (part {number} of {len(parts)})"
            row = {
                "knowledge_id": knowledge_id(topic.topic_id, number),
                "condition": wanted.condition,
                "category": category,
                "title": title,
                "chunk_text": part,
                "source_name": SOURCE_NAME,
                "source_url": topic.url,
                "source_license_notes": notes,
            }
            row_errors = check(row)
            for error in row_errors:
                if error not in errors:
                    errors.append(error)
            if "prohibited_medical_advice" in row_errors:
                matches.extend(explain_prohibited(row["title"], row["chunk_text"]))
            topic_rows.append(row)

        if errors:
            rejection: dict[str, Any] = {"topicId": topic.topic_id, "title": topic.title, "errors": errors}
            if matches:
                rejection["matches"] = matches[:3]
            result.rejected.append(rejection)
            continue
        result.rows.extend(topic_rows)
        result.imported_topics += 1

    return result


# ── Fetching ─────────────────────────────────────────────────────────────────────────────


def latest_file_date(index_html: str) -> str:
    """The newest dated health-topics file listed on MedlinePlus's XML page (YYYY-MM-DD)."""
    dates = sorted(set(_FILE_PATTERN.findall(index_html)))
    if not dates:
        raise RuntimeError("No mplus_topics_<date>.xml file is listed on the MedlinePlus XML page.")
    return dates[-1]


def fetch_topics_file(
    cache_dir: str | Path,
    *,
    contact: str = "",
    client: httpx.Client | None = None,
) -> tuple[Path, str]:
    """Path of the latest MedlinePlus file in ``cache_dir`` (downloaded only if not already there) and
    its date. MedlinePlus updates the file once a day, so one download per date is all that is needed."""
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    user_agent = "PeerLiv-trusted-knowledge-importer" + (f" ({contact})" if contact else "")
    owns_client = client is None
    http = client or httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": user_agent})
    try:
        index = http.get(INDEX_URL)
        index.raise_for_status()
        date = latest_file_date(index.text)
        target = folder / f"mplus_topics_{date}.xml"
        if target.exists() and target.stat().st_size > 0:
            return target, date

        partial = target.with_suffix(".xml.part")
        with http.stream("GET", FILE_URL.format(date=date)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        partial.replace(target)  # never leave a half-written file that looks complete
        return target, date
    finally:
        if owns_client:
            http.close()


def find_topics(topics: list[Topic], query: str, limit: int = 40) -> list[Topic]:
    needle = query.strip().lower()
    return [topic for topic in topics if needle and needle in topic.title.lower()][:limit]


def write_rows(path: str | Path, rows: list[dict[str, str]]) -> None:
    Path(path).write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
