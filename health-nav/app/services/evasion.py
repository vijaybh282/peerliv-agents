"""Undo the usual tricks for slipping a phrase past a text filter.

Safety matching (app/services/red_flags.py) is a plain phrase matcher, so "su1c1de", "s u i c i d e",
"su​icide" (a zero-width space), "ѕuicide" (a Cyrillic letter) or "ｓｕｉｃｉｄｅ" (full-width) would
all get past it. ``variants`` returns several plain readings of a message; a filter should treat the
message as matching if ANY of them matches. The readings only ever add matches, so the original text
still matches exactly what it matched before, and negation ("I don't have chest pain") is judged
on each reading as usual.

The same rules are implemented for the .NET keyword filter in
PeerLiv.API/Services/Moderation/EvasionNormalizer.cs. Keep the two in step.
"""

from __future__ import annotations

import re
import unicodedata

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})

# Letters from other alphabets that look like Latin letters (Cyrillic and Greek).
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
        "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "к": "k", "м": "m", "т": "t", "ѵ": "v",
        "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "υ": "u",
        "ε": "e", "χ": "x",
    }
)

# Characters people use for letters. "1" is ambiguous (i or l), so it gets one reading each.
_LEET = {"0": "o", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}

_VARIATION_SELECTORS = re.compile("[︀-️]")
_INTRA_WORD_SEPARATORS = re.compile(r"(?<=[a-z])[.\-_*~|+](?=[a-z])")
_SPACED_LETTERS = re.compile(r"(?<![a-z0-9])(?:[a-z][\s.\-_*]+){2,}[a-z](?![a-z0-9])")
_TOKEN = re.compile(r"[a-z0-9@$]+")
_WHITESPACE = re.compile(r"\s+")


def canonical(text: str | None) -> str:
    """Lower-case plain text: Unicode-normalised, with invisible characters, accents and look-alike
    letters from other alphabets removed or mapped to plain Latin."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    # Zero-width characters, soft hyphens, bidi controls and the like (category Cf), and variation
    # selectors, are invisible to a reader but split a word for a matcher.
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = _VARIATION_SELECTORS.sub("", text)
    text = _strip_latin_accents(text)
    text = text.translate(_APOSTROPHES).lower().translate(_HOMOGLYPHS)
    return _WHITESPACE.sub(" ", text).strip()


def _strip_latin_accents(text: str) -> str:
    """Drop combining marks that sit on a plain Latin letter. Marks in other scripts (the vowel
    signs of Hindi or Telugu) are part of the letters and are kept."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.category(ch) == "Mn" and out and out[-1].isascii() and out[-1].isalpha():
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def variants(text: str | None) -> list[str]:
    """Plain readings of ``text``, most literal first. A message matches if any reading does."""
    base = canonical(text)
    if not base:
        return []

    joined = _join_spaced_letters(_INTRA_WORD_SEPARATORS.sub("", base))
    leet_i = _leet(joined, one="i")
    leet_l = _leet(joined, one="l")
    stems = [joined, leet_i, leet_l]

    readings = [base, *stems]
    for keep in (1, 2):
        readings.extend(_collapse_repeats(stem, keep) for stem in stems)
    return list(dict.fromkeys(readings))


def _join_spaced_letters(text: str) -> str:
    """"s u i c i d e" and "s.u.i.c.i.d.e" become "suicide"."""
    return _SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-_*]+", "", m.group(0)), text)


def _leet(text: str, *, one: str) -> str:
    """Replace look-alike digits and symbols, but only inside words that also have letters, so a
    plain number such as "3 days" is left alone."""
    mapping = {**_LEET, "1": one}

    def fix(match: re.Match[str]) -> str:
        token = match.group(0)
        has_letter = any(c.isalpha() for c in token)
        has_leet = any(c in mapping for c in token)
        if not (has_letter and has_leet and len(token) >= 3):
            return token
        return "".join(mapping.get(c, c) for c in token)

    return _TOKEN.sub(fix, text)


def _collapse_repeats(text: str, keep: int) -> str:
    """Runs of three or more of one letter shrink to ``keep``: "suiiicide" and "killll"."""
    return re.sub(r"([a-z])\1{2,}", lambda m: m.group(1) * keep, text)
