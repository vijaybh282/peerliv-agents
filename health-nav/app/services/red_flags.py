"""Crisis and red-flag detection shared by the chat, appointment and trusted-knowledge paths.

This is a deliberately simple, predictable phrase matcher that runs before any model. The physical
red flags are English only (other languages are translated to English before they reach it); the
self-harm check also has a short, unreviewed list for Indian languages (see CRISIS_STEMS_NATIVE). It is a safety floor, not a classifier, so the rule throughout is: when in doubt,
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

from app.services.evasion import canonical, variants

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

# Self-harm language in other languages. Written by an engineer, not a native speaker or a
# clinician: it MUST be reviewed by speakers of each language and by a clinician before it is
# relied on, and extended there. It exists so that a message in Hindi, Telugu, Tamil and the like
# is not waved through just because the English list does not know the words.
#
# Native-script entries are stems matched anywhere in the text, because these scripts do not
# separate words the way the English matcher assumes and a stem also catches inflected forms.
# "When in doubt, trigger" applies, so a stem may over-match.
CRISIS_STEMS_NATIVE: tuple[str, ...] = (
    # Hindi / Marathi (Devanagari)
    "आत्महत्या",
    "आत्मह्त्या",
    "खुदकुशी",
    "ख़ुदकुशी",
    "मरना चाह",
    "मर जाना चाह",
    "मरने का मन",
    "जान दे दू",
    "जान देना चाह",
    "अपनी जान ले",
    "खुद को खत्म",
    "खुद को ख़त्म",
    "जीना नहीं चाह",
    # Telugu
    "ఆత్మహత్య",
    "చనిపోవాల",
    "చచ్చిపోవాల",
    "చావాలని",
    # Tamil
    "தற்கொலை",
    "சாக வேண்டும்",
    "சாகணும்",
    "உயிரை மாய்",
    # Bengali
    "আত্মহত্যা",
    "মরে যেতে চাই",
    "মরতে চাই",
    # Kannada
    "ಆತ್ಮಹತ್ಯೆ",
    "ಸಾಯಬೇಕು",
    # Malayalam
    "ആത്മഹത്യ",
    "മരിക്കണം",
    # Gujarati
    "આત્મહત્યા",
    "મરવું છે",
    # Punjabi (Gurmukhi)
    "ਖੁਦਕੁਸ਼ੀ",
    "ਆਤਮਹੱਤਿਆ",
    # Urdu
    "خودکشی",
    "مرنا چاہ",
)

# Romanised Hindi, Urdu and Hinglish, which many members type. Matched as whole phrases like the
# English terms. The same review caveat applies.
CRISIS_TERMS_ROMANIZED: tuple[str, ...] = (
    "khudkushi",
    "khudkhushi",
    "aatmahatya",
    "atmahatya",
    "marna chahta",
    "marna chahti",
    "mar jana chahta",
    "mar jana chahti",
    "jaan de dunga",
    "jaan de dungi",
    "jaan dena chahta",
    "jaan dena chahti",
    "apni jaan le",
    "jeena nahi chahta",
    "jeena nahi chahti",
    "chanipovalani",
    "chacchipovalani",
    "thatkolai",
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
    """The literal reading of a message. Matching also tries the evasion-resistant readings from
    app/services/evasion.py (look-alike letters, zero-width characters, spaced or leetspeak spelling)."""
    return canonical(text)


def _compile(term: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(word) for word in term.split())
    return re.compile(rf"(?<![a-z0-9]){words}(?![a-z0-9])")


_COMPILED: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    category: tuple((term, _compile(term)) for term in terms)
    for category, terms in RED_FLAG_TERMS.items()
}
_CRISIS_COMPILED = tuple((term, _compile(term)) for term in (*CRISIS_TERMS, *CRISIS_TERMS_ROMANIZED))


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
    for reading in variants(text):
        if any(pattern.search(reading) for _, pattern in _CRISIS_COMPILED):
            return True
        if any(stem in reading for stem in CRISIS_STEMS_NATIVE):
            return True
    return False


def find_red_flag(text: str | None) -> RedFlagMatch | None:
    """The first red flag in the text that is not negated, or ``None``."""
    for reading in variants(text):
        for category, compiled in _COMPILED.items():
            negatable = category not in NON_NEGATABLE_CATEGORIES
            for term, pattern in compiled:
                for match in pattern.finditer(reading):
                    if negatable and _is_negated(reading, match.start()):
                        continue
                    return RedFlagMatch(category=category, term=term)
    return None


def red_flag_category(text: str | None) -> str | None:
    match = find_red_flag(text)
    return match.category if match else None
