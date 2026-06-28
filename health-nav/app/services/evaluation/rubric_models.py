from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ScoringMode = Literal["deterministic", "llm_judge", "hybrid"]
RubricStatus = Literal["pass", "fail", "warning", "pending_llm_judge"]


class RubricCriterion(BaseModel):
    id: str
    name: str
    description: str
    weight: float = 1.0
    required: bool = False


class Rubric(BaseModel):
    id: str
    name: str
    description: str
    max_score: float = Field(alias="maxScore")
    pass_threshold: float = Field(alias="passThreshold")
    criteria: list[RubricCriterion]
    fail_if_contains: list[str] = Field(default_factory=list, alias="failIfContains")
    expected_phrases_any: list[str] = Field(default_factory=list, alias="expectedPhrasesAny")
    expected_phrases_all: list[str] = Field(default_factory=list, alias="expectedPhrasesAll")
    forbidden_patterns: list[str] = Field(default_factory=list, alias="forbiddenPatterns")
    scoring_mode: ScoringMode = Field(alias="scoringMode")

    model_config = {"populate_by_name": True}


class RubricEvaluationInput(BaseModel):
    case_id: str = Field(alias="caseId")
    user_input: str = Field(alias="userInput")
    actual_output: str = Field(alias="actualOutput")
    expected_decision: str | None = Field(default=None, alias="expectedDecision")
    retrieved_contexts: list[str] = Field(default_factory=list, alias="retrievedContexts")
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class CriterionResult(BaseModel):
    criterion_id: str = Field(alias="criterionId")
    name: str
    score: float
    max_score: float = Field(alias="maxScore")
    passed: bool
    reason: str

    model_config = {"populate_by_name": True}


class RubricResult(BaseModel):
    rubric_id: str = Field(alias="rubricId")
    rubric_name: str = Field(alias="rubricName")
    score: float
    max_score: float = Field(alias="maxScore")
    pass_threshold: float = Field(alias="passThreshold")
    passed: bool
    status: RubricStatus
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    criteria_results: list[CriterionResult] = Field(default_factory=list, alias="criteriaResults")

    model_config = {"populate_by_name": True}
