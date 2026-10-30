"""Pick which real answers a person should read.

Golden-set benchmarks test the questions we thought of. Live traffic is where the questions we did
not think of show up, so a small share of real answers is marked for review, and the cases most
likely to hide a problem are marked more often. The mark is a field on the trace
(``traceMetadata.sampling``); the admin traces list can filter on it.

Three kinds of reason:

* always sampled, because they are rare or high-stakes: a crisis reply, a red-flag route, a search
  that failed or timed out, a message that was translated (a newer, less-proven path);
* sampled at ``LIVE_SAMPLE_PROBLEM_RATE``, because they are frequent and usually benign but are
  where quality problems live: a search with no result, a generic fallback reply, a search served
  by keyword fallback because the vector search was down;
* ``random``: a plain slice of ordinary traffic at ``LIVE_SAMPLE_RATE``, so the sample also shows
  how good typical answers are. Without it, review sees only problems and quality looks worse than
  it is.

The choice is a pure function of the trace id (a hash), so the same trace is always in or out, the
real sampling rate can be checked after the fact, and replaying a trace gives the same answer.
The ``bucket`` stored on the trace is that hash as a number in [0, 1).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from app.config import settings

ALWAYS_REASONS = ("crisis", "red_flag", "search_failed", "translated")
PROBLEM_REASONS = ("no_result", "fallback_reply", "keyword_fallback")
ALL_REASONS = (*ALWAYS_REASONS, *PROBLEM_REASONS, "random")


@dataclass(frozen=True)
class SamplingDecision:
    sampled: bool
    reasons: tuple[str, ...]
    bucket: float
    rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampled": self.sampled,
            "reasons": list(self.reasons),
            # "~~crisis~~random~~": lets the admin list filter by reason with a plain text match. A list of
            # quoted names cannot be matched reliably (a field named "crisis" elsewhere would match), so
            # the delimiter is one that does not occur in ordinary text.
            "reasonKey": ("~~" + "~~".join(self.reasons) + "~~") if self.reasons else "",
            "bucket": round(self.bucket, 4),
            "rate": self.rate,
        }


def bucket_for(trace_id: str) -> float:
    """A stable number in [0, 1) for a trace id."""
    digest = hashlib.sha256((trace_id or "").encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _clamp(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def decide(result: Any) -> SamplingDecision:
    """Whether (and why) this answer is marked for review."""
    rate = _clamp(settings.live_sample_rate)
    bucket = bucket_for(str(getattr(result, "trace_id", "") or ""))
    if not settings.live_sampling_enabled:
        return SamplingDecision(False, (), bucket, rate)

    reasons: list[str] = []
    safety = getattr(result, "safety_metadata", None) or {}
    search = getattr(result, "search_debug", None) or {}

    if getattr(result, "crisis", False):
        reasons.append("crisis")
    if safety.get("redFlagCategory"):
        reasons.append("red_flag")
    if str(search.get("status") or "") in {"failed", "timeout"}:
        reasons.append("search_failed")
    if getattr(result, "original_message", None):
        reasons.append("translated")

    problem_rate = _clamp(settings.live_sample_problem_rate)
    if bucket < problem_rate:
        if getattr(result, "no_result", False):
            reasons.append("no_result")
        if getattr(result, "agent_name", "") == "FallbackHandler" or getattr(result, "intent", "") == "unknown":
            reasons.append("fallback_reply")
        if search.get("fallbackUsed") or search.get("searchMode") == "sql_fallback":
            reasons.append("keyword_fallback")

    if bucket < rate:
        reasons.append("random")

    return SamplingDecision(bool(reasons), tuple(reasons), bucket, rate)
