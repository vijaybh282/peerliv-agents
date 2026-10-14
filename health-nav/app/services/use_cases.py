import re
from typing import Literal


PriorityUseCase = Literal[
    "newly_diagnosed",
    "experience_search",
    "emotional_support",
    "first_post_help",
    "community_entry",
]


_FIRST_POST_RE = re.compile(
    r"\b("
    r"first post|new here|don['\u2019]t know what to write|dont know what to write|do not know what to write|"
    r"not sure what to write|help me write|write my post|draft (a )?post|"
    r"what should i (write|post)|how should i post|blank page"
    r")\b",
    re.IGNORECASE,
)

_NEWLY_DIAGNOSED_RE = re.compile(
    r"\b("
    r"newly diagnosed|just diagnosed|got diagnosed|recently diagnosed|"
    r"diagnosed with|diagnosis.*(lost|scared|overwhelmed|confused)|"
    r"don['\u2019]t know where to start|dont know where to start|do not know where to start|where do i start|"
    r"where should i begin|what now|feeling lost"
    r")\b",
    re.IGNORECASE,
)

_EXPERIENCE_SEARCH_RE = re.compile(
    r"\b("
    r"has anyone else|has anyone|did anyone|anyone else|anyone here|anyone tried|"
    r"others? (had|have|dealt|experienced|felt)|others who|how do others|"
    r"anyone dealt|anyone experience|peer experiences?|people with|"
    r"side effects?|symptoms?|is this normal|does anyone|what worked for others"
    r")\b",
    re.IGNORECASE,
)

# Phrases that ask *other members* about their experience. "symptoms" and "side effects"
# are deliberately absent: they also appear in plain educational questions.
_PEER_EXPERIENCE_RE = re.compile(
    r"\b("
    r"has anyone|does anyone|did anyone|anyone else|anyone here|anyone tried|"
    r"anyone dealt|anyone experience|others? who|how do others|"
    r"what worked for others|peer experiences?"
    r")\b",
    re.IGNORECASE,
)

# Use cases where the person is talking about themselves or asking peers. These win
# over the education keyword rule, which fires on bare condition names like "pcos".
_PEER_ORIENTED_USE_CASES = frozenset(
    {"newly_diagnosed", "emotional_support", "first_post_help", "community_entry"}
)

_EMOTIONAL_SUPPORT_RE = re.compile(
    r"\b("
    r"i['\u2019]?m struggling|i am struggling|struggling today|having a hard day|"
    r"feel alone|feeling alone|feel scared|feeling scared|overwhelmed|"
    r"burned out|burnt out|tired of this|can['\u2019]?t handle this today|"
    r"coping|need support|need someone to understand|rough day"
    r")\b",
    re.IGNORECASE,
)

_COMMUNITY_ENTRY_RE = re.compile(
    r"\b("
    r"which community|what community|where should i post|where do i post|"
    r"right community|recommend.*community|best community|which group|"
    r"what group|where does this belong|post this in"
    r")\b",
    re.IGNORECASE,
)


def detect_priority_use_case(message: str | None) -> PriorityUseCase | None:
    text = _clean(message)
    if not text:
        return None

    if _FIRST_POST_RE.search(text):
        return "first_post_help"

    if _NEWLY_DIAGNOSED_RE.search(text):
        return "newly_diagnosed"

    if _COMMUNITY_ENTRY_RE.search(text):
        return "community_entry"

    if _EXPERIENCE_SEARCH_RE.search(text):
        return "experience_search"

    if _EMOTIONAL_SUPPORT_RE.search(text):
        return "emotional_support"

    return None


def is_peer_oriented_message(message: str | None) -> bool:
    """True when the message asks peers for experience or is a personal/emotional share.

    Such messages must not be captured by the health-education keyword rule just
    because they mention a condition name.
    """
    text = _clean(message)
    if not text:
        return False
    return bool(_PEER_EXPERIENCE_RE.search(text)) or (
        detect_priority_use_case(text) in _PEER_ORIENTED_USE_CASES
    )


def intent_for_use_case(use_case: PriorityUseCase) -> str:
    if use_case == "first_post_help":
        return "rewrite_post"
    if use_case in {"newly_diagnosed", "community_entry"}:
        return "find_community"
    if use_case in {"experience_search", "emotional_support"}:
        return "search_posts"
    return "unknown"


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()
