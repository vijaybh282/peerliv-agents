from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from evals.rubrics.rubric_models import RubricResult


class EvalImportPreviewRequest(BaseModel):
    file_name: str = Field(alias="fileName")
    content: Any

    model_config = {"populate_by_name": True}


class EvalRunStaticRequest(BaseModel):
    evaluation_id: str = Field(alias="evaluationId")
    content: Any
    ragas_metrics: list[str] = Field(
        default_factory=lambda: ["faithfulness", "context_precision", "answer_relevancy"],
        alias="ragasMetrics",
    )
    include_deterministic_checks: bool = Field(default=True, alias="includeDeterministicChecks")
    skip_no_result_for_ragas: bool = Field(default=True, alias="skipNoResultForRagas")

    model_config = {"populate_by_name": True}


class EvalRunStartResponse(BaseModel):
    run_id: str = Field(alias="runId")
    evaluation_id: str = Field(alias="evaluationId")
    status: Literal["not_started", "running", "completed", "failed"]
    progress_percent: int = Field(alias="progressPercent")
    progress_message: str = Field(alias="progressMessage")

    model_config = {"populate_by_name": True}


class EvalImportSummary(BaseModel):
    evaluation_id: str = Field(alias="evaluationId")
    file_name: str = Field(alias="fileName")
    generated_at_utc: str | None = Field(default=None, alias="generatedAtUtc")
    source: str | None = None
    retrieval_mode: str | None = Field(default=None, alias="retrievalMode")
    total_candidates: int = Field(alias="totalCandidates")
    exported: int
    converted_cases: int = Field(alias="convertedCases")
    with_context_cases: int = Field(alias="withContextCases")
    no_result_cases: int = Field(alias="noResultCases")
    weak_result_cases: int = Field(alias="weakResultCases")
    false_positive_cases: int = Field(alias="falsePositiveCases")
    label_counts: dict[str, int] = Field(default_factory=dict, alias="labelCounts")

    model_config = {"populate_by_name": True}


class EvalRagasScores(BaseModel):
    faithfulness: float | None = None
    context_precision: float | None = None
    answer_relevancy: float | None = None


class EvalDeterministicResult(BaseModel):
    passed: bool
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    case_id: str = Field(alias="caseId")
    query: str
    category: str | None = None
    labels: list[str] = Field(default_factory=list)
    context_count: int = Field(alias="contextCount")
    status: Literal["passed", "failed", "warning", "skipped"]
    ragas: EvalRagasScores | None = None
    deterministic: EvalDeterministicResult | None = None
    source_trace_id: str | None = Field(default=None, alias="sourceTraceId")
    conversation_id: str | None = Field(default=None, alias="conversationId")
    answer: str | None = None
    contexts: list[str] | None = None
    reference: str | None = None
    rubric_results: list[RubricResult] = Field(default_factory=list, alias="rubricResults")
    rubric_score: float | None = Field(default=None, alias="rubricScore")
    rubric_passed: bool | None = Field(default=None, alias="rubricPassed")
    rubric_failures: list[str] = Field(default_factory=list, alias="rubricFailures")
    final_verdict: Literal["pass", "fail", "warning", "pending_llm_judge"] | None = Field(
        default=None,
        alias="finalVerdict",
    )

    model_config = {"populate_by_name": True}


class EvalSummary(BaseModel):
    total_cases: int = Field(alias="totalCases")
    ragas_evaluated_cases: int = Field(alias="ragasEvaluatedCases")
    deterministic_evaluated_cases: int = Field(alias="deterministicEvaluatedCases")
    passed: int
    failed: int
    warnings: int
    skipped: int
    average_faithfulness: float | None = Field(default=None, alias="averageFaithfulness")
    average_context_precision: float | None = Field(default=None, alias="averageContextPrecision")
    average_answer_relevancy: float | None = Field(default=None, alias="averageAnswerRelevancy")
    no_result_pass_rate: float | None = Field(default=None, alias="noResultPassRate")

    model_config = {"populate_by_name": True}


class EvalResult(BaseModel):
    evaluation_id: str = Field(alias="evaluationId")
    status: Literal["not_started", "running", "completed", "failed"]
    summary: EvalSummary
    cases: list[EvalCaseResult]
    errors: list[str] | None = None
    run_id: str | None = Field(default=None, alias="runId")
    progress_percent: int | None = Field(default=None, alias="progressPercent")
    progress_message: str | None = Field(default=None, alias="progressMessage")

    model_config = {"populate_by_name": True}


class EvalRunStatus(BaseModel):
    run_id: str = Field(alias="runId")
    evaluation_id: str = Field(alias="evaluationId")
    status: Literal["not_started", "running", "completed", "failed"]
    progress_percent: int = Field(alias="progressPercent")
    progress_message: str = Field(alias="progressMessage")
    result: EvalResult | None = None
    error: str | None = None

    model_config = {"populate_by_name": True}
