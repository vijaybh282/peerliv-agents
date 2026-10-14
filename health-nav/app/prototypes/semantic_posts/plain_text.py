from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

EXCERPT_MAX_CHARS = 400


def normalize_text(value: str | None) -> str:
    """Strip HTML tags and entities and collapse whitespace."""
    text = _HTML_TAG_RE.sub(" ", value or "")
    text = html.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def make_excerpt(value: str | None, max_chars: int = EXCERPT_MAX_CHARS) -> str:
    """Plain-text preview for display, cut at a word boundary."""
    text = normalize_text(value)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    return f"{cut or text[:max_chars]}..."
