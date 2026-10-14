"""One definition of the PeerLiv communities and the names people use for them.

The slugs are the ``Category.Slug`` values in the PeerLiv database; posts are indexed with them
as ``communityId``. This used to be copied into health-nav (twice) and the MCP server, and the
copies disagreed, so a follow-up could produce a community id that the search code then silently
replaced with ``general``.

Add a community here, once, and every service picks it up.
"""

from __future__ import annotations

import re

# Slugs of the communities that exist. Services that must be strict (the MCP server validates
# before calling the backend) check membership here. Search does not: a community that is newer
# than this list is searched as given, and simply returns nothing if it has no posts.
KNOWN_COMMUNITY_SLUGS: frozenset[str] = frozenset(
    {"diabetes", "general", "mental-health", "pcos", "skin-acne", "thyroid"}
)

# Exact names, in lower case with single spaces, that mean a community. Used to normalise a
# community id or name that was typed or sent by a client.
COMMUNITY_ALIASES: dict[str, str] = {
    "acne": "skin-acne",
    "acne skin": "skin-acne",
    "acne-skin": "skin-acne",
    "acne_skin": "skin-acne",
    "skin": "skin-acne",
    "skin acne": "skin-acne",
    "skin / acne": "skin-acne",
    "skin health": "skin-acne",
    "skincare": "skin-acne",
    "mental health": "mental-health",
    "mental wellness": "mental-health",
    "real people not medical websites": "general",
    "real-people-not-medical-websites": "general",
}

# Words and phrases that, appearing in a sentence, point at a community. Used to notice a request
# like "only in PCOS" in a follow-up. Deliberately limited to communities that exist.
COMMUNITY_MENTIONS: dict[str, str] = {
    "acne": "skin-acne",
    "acne skin": "skin-acne",
    "acne-skin": "skin-acne",
    "skin": "skin-acne",
    "skin acne": "skin-acne",
    "skin health": "skin-acne",
    "skincare": "skin-acne",
    "diabetes": "diabetes",
    "blood sugar": "diabetes",
    "glucose": "diabetes",
    "pcos": "pcos",
    "polycystic": "pcos",
    "thyroid": "thyroid",
    "mental health": "mental-health",
    "mental wellness": "mental-health",
    "anxiety": "mental-health",
    "depression": "mental-health",
}


def slugify(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")


def canonical_slug(value: str | None) -> str:
    """The slug for a community id or name: an alias if there is one, otherwise the slugified text.

    Returns an empty string when there is nothing usable. The result is not checked against
    ``KNOWN_COMMUNITY_SLUGS``; use ``is_known_community`` for that.
    """
    cleaned = re.sub(r"\s+", " ", (value or "").strip().lower())
    if not cleaned:
        return ""
    if cleaned in COMMUNITY_ALIASES:
        return COMMUNITY_ALIASES[cleaned]
    slug = slugify(cleaned)
    return COMMUNITY_ALIASES.get(slug, slug)


def is_known_community(value: str | None) -> bool:
    return canonical_slug(value) in KNOWN_COMMUNITY_SLUGS


def find_mentioned_community(text: str | None) -> str | None:
    """The community a sentence mentions, if it mentions one that exists."""
    lowered = (text or "").lower()
    for phrase, slug in COMMUNITY_MENTIONS.items():
        if phrase in lowered:
            return slug
    return None
