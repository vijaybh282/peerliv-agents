"""Check the email text a model wrote before it can reach a member.

The model reads a post and the recipient's recent post titles, both written by members, so a post can
try to make it put something in the email: a phishing link, a phone number, an instruction. The
prompt tells it not to, but a prompt is not a guarantee, so the copy is checked here as well. The
email is meant to be plain warm text that points at a post, so a link, an address, a phone number,
markup or text addressed to an AI system is never legitimate, and the notification falls back to the
fixed template instead.
"""

from __future__ import annotations

import re

from shared.prompt_safety import find_instruction_probes

_URL = re.compile(r"https?://|www\.|\b(?:bit\.ly|tinyurl\.com|t\.me|wa\.me)\b", re.IGNORECASE)
_DOMAIN = re.compile(
    r"\b[a-z0-9][a-z0-9-]*\.(?:com|in|org|net|io|co|me|ly|xyz|info|app|link|ai|dev|site|online|shop|store|top|ru|cn)\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w])")
_MARKUP = re.compile(r"[<>`]|\]\(|\{\{|\}\}")


def unsafe_reason(subject: str, body: str) -> str | None:
    """Why this email copy must not be sent, or ``None`` when it is plain text without those things."""
    text = f"{subject}\n{body}"
    if _MARKUP.search(text):
        return "markup"
    if _URL.search(text) or _DOMAIN.search(text):
        return "link"
    if _EMAIL.search(text):
        return "email_address"
    if _PHONE.search(text):
        return "phone_number"
    if find_instruction_probes(text):
        return "instruction_like_text"
    if not subject.strip() or not body.strip():
        return "empty"
    return None
