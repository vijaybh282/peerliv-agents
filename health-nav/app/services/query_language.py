"""Understand messages written in an Indian language by translating them to English first.

Everything after this point (safety, intent rules, topic map, response templates and the posts
themselves) is English. Embeddings alone do not bridge that gap for native scripts: on the dev
index, romanised Hinglish ("metformin lene ke baad pet kharab rehta hai") found the right post
with a cosine score of 0.40 to 0.50, but the same question in Devanagari or Telugu scored 0.10 to
0.25, no better than an unrelated question, and Telugu retrieved the wrong posts.

So a message written mostly in a non-Latin script is translated to English once, up front, and the
rest of the workflow sees the English text. Romanised text is left alone. Replies are still in
English; translating them back is a separate decision.

Translation never blocks a message: if it fails or gives nothing usable, the original text is used.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass

from app.config import settings
from app.prototypes.semantic_posts.cache import TTLCache, sha256_hex

logger = logging.getLogger(__name__)

# Share of letters that must be non-Latin before a message is translated.
NON_LATIN_SHARE = 0.3
_TRANSLATION_TTL_SECONDS = 24 * 60 * 60
_MAX_TRANSLATION_GROWTH = 4
_TRANSLATION_CACHE = TTLCache(maxsize=1024)

_PROMPT = """Translate this message from a health-support community member into plain English.
Keep medical terms, medicine names, numbers and units exactly. Do not answer it, explain it or add
anything. If part of it is already English, keep that part. Reply with only the translation.

Message:
\"\"\"{message}\"\"\""""


@dataclass(frozen=True)
class LanguageResult:
    """What the workflow should use in place of the member's text."""

    text: str
    original: str | None = None
    script: str | None = None
    translated: bool = False
    reason: str | None = None


def dominant_non_latin_script(text: str | None) -> str | None:
    """The script (for example ``DEVANAGARI``) when most letters are not Latin, else ``None``."""
    letters = [ch for ch in text or "" if ch.isalpha()]
    if not letters:
        return None

    counts: dict[str, int] = {}
    latin = 0
    for ch in letters:
        script = unicodedata.name(ch, "").split(" ")[0]
        if script == "LATIN":
            latin += 1
        else:
            counts[script or "UNKNOWN"] = counts.get(script or "UNKNOWN", 0) + 1

    non_latin = sum(counts.values())
    if non_latin / len(letters) < NON_LATIN_SHARE:
        return None
    return max(counts, key=counts.get)


async def prepare_message(text: str, *, llm=None) -> LanguageResult:
    """Return the English text to run the workflow on, translating when the message needs it."""
    script = dominant_non_latin_script(text)
    if script is None:
        return LanguageResult(text=text)
    if not settings.query_translation_enabled:
        return LanguageResult(text=text, script=script, reason="translation_disabled")

    key = sha256_hex(text.strip())
    cached = _TRANSLATION_CACHE.get(key)
    if cached:
        return LanguageResult(text=cached, original=text, script=script, translated=True, reason="cached")

    try:
        if llm is None:
            from app.services.llm import get_llm

            llm = get_llm(temperature=0)
        reply = await llm.ainvoke(_PROMPT.format(message=text.strip()))
        english = str(getattr(reply, "content", reply) or "").strip().strip('"').strip()
    except Exception as exc:  # a failed translation must never block the member's message
        logger.warning("query_translation_failed script=%s error=%s", script, type(exc).__name__)
        return LanguageResult(text=text, script=script, reason=f"translation_failed:{type(exc).__name__}")

    if not _usable(english, text):
        logger.warning("query_translation_unusable script=%s", script)
        return LanguageResult(text=text, script=script, reason="translation_unusable")

    _TRANSLATION_CACHE.set(key, english, ttl_seconds=_TRANSLATION_TTL_SECONDS)
    return LanguageResult(text=english, original=text, script=script, translated=True)


def _usable(english: str, original: str) -> bool:
    if not english:
        return False
    # The model is told to only translate; a long reply means it answered or explained instead.
    if len(english) > max(len(original) * _MAX_TRANSLATION_GROWTH, 200):
        return False
    # A "translation" that is still mostly non-Latin did not translate.
    return dominant_non_latin_script(english) is None


def clear_translation_cache() -> None:
    _TRANSLATION_CACHE.clear()
