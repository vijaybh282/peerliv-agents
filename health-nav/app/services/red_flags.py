"""Crisis and red-flag detection shared by the chat, appointment and trusted-knowledge paths.

This is a deliberately simple, predictable, English-only phrase matcher that runs before any
model. It is a safety floor, not a classifier, so the rule throughout is: when in doubt,
trigger. A false alarm costs one compassionate "please get help" reply; a miss can cost much more.

- Terms match whole words and phrases, not substrings, and curly apostrophes are normalised.
- Self-harm language is never treated as negated.
- A physical red flag is treated as negated only when a negation word sits directly before it in
  the same clause ("I don't have chest pain", "no chest pain"). A comma, "but", "and" or similar
  ends that scope, so "no fever and chest pain" still triggers.

The term lists below were written by engineers. They should be reviewed by a clinician before
being relied on, and extended there rather than in the matching code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CRISIS_TERMS: tuple[str, ...] = (
    "suicide",
    "suicidal",
    "kill myself",
    "end my life",
    "take my own life",
    "end it all",
    "want to die",
    "better off dead",
    "self harm",
    "self-harm",
    "hurt myself",
    "harm myself",
    "do not want to wake up",
    "don't want to wake up",
    "cannot go on",
    "can't go on",
    "not safe with myself",
)

RED_FLAG_TERMS: dict[str, tuple[str, ...]] = {
    "chest_pain": (
        "chest pain",
        "chest pressure",
        "chest tightness",
        "having a heart attack",
    ),
    "breathing_difficulty": (
        "cannot breathe",
        "can't breathe",
        "can't catch my breath",
        "breathing difficulty",
        "difficulty breathing",
        "trouble breathing",
        "struggling to breathe",
        "hard to breathe",
        "shortness of breath",
        "short of breath",
    ),
    "stroke_like_symptoms": (
        "face droop",
        "face drooping",
        "slurred speech",
        "stroke symptoms",
        "one side weakness",
        "weakness on one side",
        "having a stroke",
    ),
    "severe_allergic_reaction": (
        "severe allergic",
        "anaphylaxis",
        "throat swelling",
        "throat is swelling",
        "swollen throat",
    ),
    "self_harm": CRISIS_TERMS,
    "dangerous_blood_sugar_symptoms": (
        "very high blood sugar",
        "very low blood sugar",
        "confusion and sweating",
        "fainting with diabetes",
    ),
    "other_emergency": (
        "overdose",
        "overdosed",
        "coughing up blood",
        "vomiting blood",
        "severe bleeding",
        "unresponsive",
        "unconscious",
    ),
}

# Categories whose terms are never treated as negated.
NON_NEGATABLE_CATEGORIES = frozenset({"self_harm"})

_NEGATION_CUES = frozenset(
    {
        "no", "not", "never", "without", "none", "neither", "nor",
        "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
        "havent", "haven't", "hasnt", "hasn't", "hadnt", "hadn't",
        "isnt", "isn't", "wasnt", "wasn't", "arent", "aren't",
        "denies", "denied", "negative",
    }
)
# Words that may sit between a negation and the symptom without changing the meaning
# ("don't HAVE chest pain", "no HISTORY OF chest pain", "never HAD ANY chest pain"). Anything
# else, such as "don't KNOW why I can't breathe" or "not SURE if chest pain", breaks the
# negation and the flag triggers.
_NEGATION_FILLER = frozenset(
    {
        "have", "having", "had", "has", "got", "any", "a", "an", "the", "of", "history",
        "sign", "signs", "symptom", "symptoms", "experience", "experiencing", "experienced",
        "feel", "feeling", "felt", "ever", "really", "actually", "currently", "been", "at", "all",
        "i", "you", "we", "they", "he", "she", "it", "there", "is", "are", "was", "were",
    }
)
_MAX_FILLER_WORDS = 5
# Anything that ends the scope of a negation.
_CLAUSE_BREAK = re.compile(r"[.,;:!?()]|\b(?:but|however|although|though|yet|and|or|except)\b")
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})


def normalize(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").translate(_APOSTROPHES).lower()).strip()


def _compile(term: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(word) for word in term.split())
    return re.compile(rf"(?<![a-z0-9]){words}(?![a-z0-9])")


_COMPILED: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    category: tuple((term, _compile(term)) for term in terms)
    for category, terms in RED_FLAG_TERMS.items()
}
_CRISIS_COMPILED = tuple((term, _compile(term)) for term in CRISIS_TERMS)


@dataclass(frozen=True)
class RedFlagMatch:
    category: str
    term: str


def _is_negated(text: str, start: int) -> bool:
    """True when the words just before ``start``, in the same clause, are a negation followed
    only by filler ("don't have", "no history of"). Anything else before the term means it is
    not negated."""
    clause = _CLAUSE_BREAK.split(text[:start])[-1]
    skipped = 0
    for word in reversed(re.findall(r"[a-z']+", clause)):
        if word in _NEGATION_CUES:
            return True
        if word in _NEGATION_FILLER and skipped < _MAX_FILLER_WORDS:
            skipped += 1
            continue
        return False
    return False


def is_crisis(text: str | None) -> bool:
    """Self-harm or suicide language. Never treated as negated."""
    normalized = normalize(text)
    return any(pattern.search(normalized) for _, pattern in _CRISIS_COMPILED)


def find_red_flag(text: str | None) -> RedFlagMatch | None:
    """The first red flag in the text that is not negated, or ``None``."""
    normalized = normalize(text)
    for category, compiled in _COMPILED.items():
        negatable = category not in NON_NEGATABLE_CATEGORIES
        for term, pattern in compiled:
            for match in pattern.finditer(normalized):
                if negatable and _is_negated(normalized, match.start()):
                    continue
                return RedFlagMatch(category=category, term=term)
    return None


def red_flag_category(text: str | None) -> str | None:
    match = find_red_flag(text)
    return match.category if match else None
