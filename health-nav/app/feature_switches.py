"""Every on/off switch that changes what members see, in one place.

Why this exists: in an incident the question is "what can I turn off, and what happens when I do?".
Each entry says what the switch controls, its default, and what a member experiences when it is
off. The list drives the read-only ``GET /v1/experimental/switches`` endpoint (so a flip can be
confirmed on the revision that is serving traffic), the ``switches`` block in every trace, and
FEATURE_SWITCHES.md, and a test checks that it matches the real settings and defaults.

Changing a switch: set the environment variable on the Container App
(``az containerapp update --set-env-vars NAME=value``). That starts a new revision, which takes
about a minute and needs no code deploy. Changes are not live-reloaded inside a running process.

Not switchable on purpose: the crisis and red-flag gate (including its look-alike-letter and
leetspeak handling), the output safety check, and the rule that retrieval is skipped for red flags.
Turning off the safety floor is never the right emergency response.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import settings


@dataclass(frozen=True)
class Switch:
    env: str
    attr: str
    default: bool
    controls: str
    when_off: str
    risk_if_changed: str = ""


SWITCHES: tuple[Switch, ...] = (
    Switch(
        "RAG_PEER_POSTS_ENABLED", "rag_peer_posts_enabled", True,
        "All retrieval of community posts: explicit post searches and the peer section of educational answers.",
        "Members are told community search is temporarily switched off; educational answers drop the peer section.",
    ),
    Switch(
        "RAG_TRUSTED_KNOWLEDGE_ENABLED", "rag_trusted_knowledge_enabled", True,
        "Retrieval of clinician-approved educational articles.",
        "The educational section says the library is temporarily switched off. Peer posts are unaffected.",
    ),
    Switch(
        "RAG_TRUSTED_ENFORCE_REFRESH_DATE", "rag_trusted_enforce_refresh_date", True,
        "Hiding approved articles whose review has expired.",
        "Expired articles are shown again.",
        "Do not turn off in normal operation: it shows content that clinicians have not re-reviewed in time.",
    ),
    Switch(
        "USE_HYBRID_SEARCH", "use_hybrid_search", False,
        "Fusing keyword results from the PeerLiv API with vector results for broad or keyword-heavy queries.",
        "Vector search only (the benchmark found it as good, and it is faster).",
    ),
    Switch(
        "SEMANTIC_LLM_RERANK_ENABLED", "semantic_llm_rerank_enabled", False,
        "Asking the chat model to reorder the closest posts (one extra model call per search).",
        "Posts stay in embedding order.",
    ),
    Switch(
        "SEMANTIC_VALIDATE_POSTS", "semantic_validate_posts", True,
        "Asking the PeerLiv API which found posts are still visible, so deleted or removed posts are not shown.",
        "Posts deleted or removed since the last sync can still appear until the next sync removes them.",
        "Leave on. Turning it off trades privacy and moderation correctness for a little speed.",
    ),
    Switch(
        "SEMANTIC_DEDUPE_RESULTS", "semantic_dedupe_results", True,
        "Showing a post once when the index holds copies of it.",
        "Duplicate posts can appear in the same answer.",
    ),
    Switch(
        "QUERY_TRANSLATION_ENABLED", "query_translation_enabled", True,
        "Translating messages written in other scripts (Hindi, Telugu, ...) to English before the workflow runs.",
        "Such messages are used as written; search finds little and intent rules miss. The self-harm word list for those scripts still works.",
    ),
    Switch(
        "POST_SYNC_ENABLED", "post_sync_enabled", False,
        "The background job that indexes new and edited posts and removes deleted ones.",
        "The index changes only on a manual sync or rebuild; new posts are not searchable by meaning until then.",
    ),
    Switch(
        "INDEX_POST_REPLIES", "index_post_replies", False,
        "Embedding a digest of each post's replies when indexing.",
        "Only the post itself is embedded.",
    ),
    Switch(
        "SEMANTIC_RESPONSE_CACHE_ENABLED", "semantic_response_cache_enabled", False,
        "Reusing cached educational answers for similar questions.",
        "Every educational question is answered fresh.",
    ),
    Switch(
        "RAG_HARD_BUDGET_EXCEEDED", "rag_hard_budget_exceeded", False,
        "A cost saver: when on, fewer posts and articles are retrieved per answer.",
        "Normal result counts.",
    ),
    Switch(
        "LIVE_SAMPLING_ENABLED", "live_sampling_enabled", True,
        "Marking a share of real answers for human review (a field on the trace; see app/services/sampling.py).",
        "No answers are marked for review. Answers and traces are otherwise unchanged.",
    ),
    Switch(
        "LIVE_JUDGE_ENABLED", "live_judge_enabled", False,
        "A model reading each sampled answer and scoring it (one extra model call per sampled answer, after the member has the answer).",
        "Sampled answers are marked but not scored; reviewers read them unfiltered by score.",
    ),
    Switch(
        "CONDENSE_QUESTION_ENABLED", "condense_question_enabled", False,
        "A model rewriting a vague follow-up (\"what about for kids?\") into a standalone question using the last few exchanges (one small model call, only for follow-ups no rule already handles).",
        "A vague follow-up is searched and classified as written, with only the last-turn memory and the follow-up rules to help.",
    ),
    Switch(
        "QUALIFIER_CHECK_ENABLED", "qualifier_check_enabled", False,
        "After a follow-up that added a detail (\"what about for kids?\"), a model checking whether any post found is actually about that detail (one small model call, only for rewritten follow-up searches that found posts).",
        "The posts found are shown with the normal introduction even when none is about the added detail.",
    ),
    Switch(
        "PROMPT_SHIELDS_ENABLED", "prompt_shields_enabled", False,
        "Azure AI Content Safety Prompt Shields reading each member message for prompt-injection attacks (one service call per message, before the rewrite and classify steps).",
        "Only the phrase rules check messages for prompt injection; paraphrased, role-play and encoded attacks are not caught.",
    ),
    Switch(
        "TRACE_VERSION_LOOKUP_ENABLED", "trace_version_lookup_enabled", True,
        "The background lookups that record the index and knowledge-base version in traces.",
        "Traces show those two versions as unknown.",
    ),
)


def current_value(switch: Switch) -> bool:
    return bool(getattr(settings, switch.attr))


def effective() -> list[dict[str, object]]:
    """The live value of every switch, for the endpoint and for traces."""
    return [
        {
            "name": switch.env,
            "value": current_value(switch),
            "default": switch.default,
            "changedFromDefault": current_value(switch) != switch.default,
            "controls": switch.controls,
            "whenOff": switch.when_off,
            "riskIfChanged": switch.risk_if_changed or None,
        }
        for switch in SWITCHES
    ]


def values() -> dict[str, bool]:
    """Just name -> value, for the trace record."""
    return {switch.env: current_value(switch) for switch in SWITCHES}
