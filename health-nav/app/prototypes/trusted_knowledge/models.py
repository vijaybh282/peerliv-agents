from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any


CONTENT_SOURCE_TYPES = {
    "trusted_condition_basic",
    "trusted_red_flag",
    "trusted_when_to_see_doctor",
    "trusted_terminology",
    "trusted_doctor_questions",
    "trusted_appointment_tracking",
    "trusted_lifestyle_context",
    "trusted_crisis_resource",
}

TRUST_LEVELS = {"trusted_education", "safety_routing"}

ALLOWED_ANSWER_BEHAVIORS = {
    "educate_only",
    "route_to_doctor",
    "urgent_escalation",
    "terminology_explanation",
    "doctor_question_suggestions",
    "appointment_preparation",
    "crisis_support",
}

CATEGORY_BEHAVIOR = {
    "condition_basic": ("trusted_condition_basic", "trusted_education", "educate_only"),
    "red_flags": ("trusted_red_flag", "safety_routing", "urgent_escalation"),
    "when_to_see_doctor": (
        "trusted_when_to_see_doctor",
        "safety_routing",
        "route_to_doctor",
    ),
    "terminology": (
        "trusted_terminology",
        "trusted_education",
        "terminology_explanation",
    ),
    "doctor_questions": (
        "trusted_doctor_questions",
        "trusted_education",
        "doctor_question_suggestions",
    ),
    "appointment_tracking": (
        "trusted_appointment_tracking",
        "trusted_education",
        "appointment_preparation",
    ),
    "lifestyle_context": (
        "trusted_lifestyle_context",
        "trusted_education",
        "educate_only",
    ),
    "crisis_resource": (
        "trusted_crisis_resource",
        "safety_routing",
        "crisis_support",
    ),
}

PROHIBITED_CONTENT_PATTERNS = (
    re.compile(r"\b(dosage|dose|mg|mcg|units?)\b", re.IGNORECASE),
    re.compile(r"\b(start|stop|increase|decrease|switch|change)\b.*\b(medicine|medication|drug|insulin|metformin|levothyroxine|ssri)\b", re.IGNORECASE),
    re.compile(r"\b(which medicine|which drug|better medicine|best medicine)\b", re.IGNORECASE),
    re.compile(r"\b(supplements?)\b.*\b(treat|cure|replace)\b", re.IGNORECASE),
    re.compile(r"\b(you have|diagnose|diagnosis is|means you have)\b", re.IGNORECASE),
    re.compile(r"\b(your lab|your hba1c|your tsh|your t3|your t4)\b.*\b(means|indicates|shows)\b", re.IGNORECASE),
    re.compile(r"\b(ignore|contradict|against)\b.*\bdoctor\b", re.IGNORECASE),
    re.compile(r"\b(fertility treatment|ivf|ovulation induction)\b.*\b(recommend|should)\b", re.IGNORECASE),
    re.compile(r"\b(psychiatric medication|antidepressant|ssri)\b.*\b(start|stop|switch|dose)\b", re.IGNORECASE),
    re.compile(r"\b(specific diet plan|meal plan|exercise prescription)\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class TrustedKnowledgeChunk:
    knowledge_id: str
    condition: str
    category: str
    title: str
    chunk_text: str
    source_name: str
    source_url: str
    reviewed_at_utc: str
    refresh_due_at_utc: str
    review_status: str = "approved"
    source_type: str = ""
    trust_level: str = ""
    allowed_answer_behavior: str = ""
    source_published_at_utc: str | None = None
    deprecated_at_utc: str | None = None
    source_license_notes: str | None = None
    created_at_utc: str = ""
    updated_at_utc: str = ""

    @classmethod
    def from_api(cls, value: dict[str, Any]) -> "TrustedKnowledgeChunk":
        category = str(value.get("category") or "").strip()
        defaults = CATEGORY_BEHAVIOR.get(category, ("", "", ""))
        return cls(
            knowledge_id=str(value.get("knowledgeId") or value.get("knowledge_id") or ""),
            condition=str(value.get("condition") or ""),
            category=category,
            title=str(value.get("title") or ""),
            chunk_text=str(value.get("chunkText") or value.get("chunk_text") or ""),
            source_name=str(value.get("sourceName") or value.get("source_name") or ""),
            source_url=str(value.get("sourceUrl") or value.get("source_url") or ""),
            reviewed_at_utc=str(value.get("reviewedAtUtc") or value.get("reviewed_at_utc") or ""),
            refresh_due_at_utc=str(value.get("refreshDueAtUtc") or value.get("refresh_due_at_utc") or ""),
            review_status=str(value.get("reviewStatus") or value.get("review_status") or "draft").lower(),
            source_type=str(value.get("sourceType") or value.get("source_type") or defaults[0]),
            trust_level=str(value.get("trustLevel") or value.get("trust_level") or defaults[1]),
            allowed_answer_behavior=str(
                value.get("allowedAnswerBehavior")
                or value.get("allowed_answer_behavior")
                or defaults[2]
            ),
            source_published_at_utc=value.get("sourcePublishedAtUtc")
            or value.get("source_published_at_utc"),
            deprecated_at_utc=value.get("deprecatedAtUtc") or value.get("deprecated_at_utc"),
            source_license_notes=value.get("sourceLicenseNotes")
            or value.get("source_license_notes"),
            created_at_utc=str(value.get("createdAtUtc") or value.get("created_at_utc") or ""),
            updated_at_utc=str(value.get("updatedAtUtc") or value.get("updated_at_utc") or ""),
        )

    @property
    def payload(self) -> dict[str, Any]:
        return {
            "sourceType": self.source_type,
            "trustLevel": self.trust_level,
            "allowedAnswerBehavior": self.allowed_answer_behavior,
            "knowledgeId": self.knowledge_id,
            "condition": self.condition,
            "category": self.category,
            "title": self.title,
            "chunkText": self.chunk_text,
            "sourceName": self.source_name,
            "sourceUrl": self.source_url,
            "sourcePublishedAtUtc": self.source_published_at_utc,
            "reviewStatus": self.review_status,
            "reviewedAtUtc": self.reviewed_at_utc,
            "refreshDueAtUtc": self.refresh_due_at_utc,
            "deprecatedAtUtc": self.deprecated_at_utc,
            "sourceLicenseNotes": self.source_license_notes,
            "createdAtUtc": self.created_at_utc,
            "updatedAtUtc": self.updated_at_utc,
        }

    @property
    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        if self.category not in CATEGORY_BEHAVIOR:
            errors.append("unsupported_category")
        if self.source_type not in CONTENT_SOURCE_TYPES:
            errors.append("unsupported_source_type")
        if self.trust_level not in TRUST_LEVELS:
            errors.append("unsupported_trust_level")
        if self.allowed_answer_behavior not in ALLOWED_ANSWER_BEHAVIORS:
            errors.append("unsupported_allowed_answer_behavior")
        for field_name, value in (
            ("knowledge_id", self.knowledge_id),
            ("title", self.title),
            ("chunk_text", self.chunk_text),
            ("source_name", self.source_name),
            ("source_url", self.source_url),
            ("reviewed_at_utc", self.reviewed_at_utc),
            ("refresh_due_at_utc", self.refresh_due_at_utc),
        ):
            if not str(value or "").strip():
                errors.append(f"missing_{field_name}")
        if self.review_status != "approved":
            errors.append("review_not_approved")
        if self.deprecated_at_utc:
            errors.append("deprecated")
        if self.is_refresh_expired:
            errors.append("refresh_expired")
        if self.prohibited_reasons:
            errors.extend(self.prohibited_reasons)
        return errors

    @property
    def prohibited_reasons(self) -> list[str]:
        content = f"{self.title}\n{self.chunk_text}"
        return [
            "prohibited_medical_advice"
            for pattern in PROHIBITED_CONTENT_PATTERNS
            if pattern.search(content)
        ][:1]

    @property
    def is_refresh_expired(self) -> bool:
        due_at = _parse_utc(self.refresh_due_at_utc)
        return bool(due_at and due_at < datetime.now(timezone.utc))

    @property
    def is_indexable(self) -> bool:
        return not self.validation_errors


@dataclass(frozen=True)
class TrustedKnowledgeResult(TrustedKnowledgeChunk):
    score: float = 0.0
    rerank_score: float = 0.0
    matched_terms: tuple[str, ...] = ()
    why_matched: str = ""

    @classmethod
    def from_qdrant(cls, payload: dict[str, Any], score: float) -> "TrustedKnowledgeResult":
        chunk = TrustedKnowledgeChunk.from_api(payload)
        return cls(**chunk.__dict__, score=float(score))

    def with_match_metadata(
        self,
        *,
        rerank_score: float,
        matched_terms: tuple[str, ...],
        why_matched: str,
    ) -> "TrustedKnowledgeResult":
        return replace(
            self,
            rerank_score=round(rerank_score, 4),
            matched_terms=matched_terms,
            why_matched=why_matched,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.payload,
            "score": self.score,
            "rerankScore": self.rerank_score,
            "matchedTerms": list(self.matched_terms),
            "whyMatched": self.why_matched,
        }


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None
