from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse

from app.config import settings
from app.schemas.evals import (
    EvalImportPreviewRequest,
    EvalImportSummary,
    EvalResult,
    EvalRunStartResponse,
    EvalRunStaticRequest,
    EvalRunStatus,
)
from app.services.evaluation_run_store import evaluation_run_store
from app.services.evaluation_workbench import (
    build_import_summary,
    load_cases_from_export,
    run_static_evaluation,
)

router = APIRouter(prefix="/internal/evals/retrieval", tags=["internal-evals"])


def _validate_service_token(token: str | None) -> None:
    expected = settings.service_token
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Invalid service token")


@router.post("/import-preview")
async def import_preview(
    request: EvalImportPreviewRequest,
    x_service_token: str | None = Header(default=None),
) -> EvalImportSummary:
    _validate_service_token(x_service_token)

    try:
        cases = load_cases_from_export(request.content)
        return build_import_summary(
            evaluation_id="preview",
            file_name=request.file_name,
            data=request.content,
            cases=cases,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/run-static/start")
async def start_static_run(
    request: EvalRunStaticRequest,
    x_service_token: str | None = Header(default=None),
) -> EvalRunStartResponse:
    _validate_service_token(x_service_token)

    try:
        load_cases_from_export(request.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    status = evaluation_run_store.start_static_run(request)
    return EvalRunStartResponse(
        runId=status.run_id,
        evaluationId=status.evaluation_id,
        status=status.status,
        progressPercent=status.progress_percent,
        progressMessage=status.progress_message,
    )


@router.get("/run-static/{run_id}/status")
async def get_static_run_status(
    run_id: str,
    x_service_token: str | None = Header(default=None),
) -> EvalRunStatus:
    _validate_service_token(x_service_token)

    try:
        return evaluation_run_store.get_status(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found.") from exc


@router.get("/run-static/{run_id}/progress")
async def stream_static_run_progress(
    run_id: str,
    x_service_token: str | None = Header(default=None),
) -> StreamingResponse:
    _validate_service_token(x_service_token)

    try:
        evaluation_run_store.get_status(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found.") from exc

    return StreamingResponse(
        evaluation_run_store.stream_status_events(run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/run-static")
async def run_static(
    request: EvalRunStaticRequest,
    x_service_token: str | None = Header(default=None),
) -> EvalResult:
    _validate_service_token(x_service_token)

    try:
        cases = load_cases_from_export(request.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await asyncio.to_thread(
        run_static_evaluation,
        request.evaluation_id,
        cases,
        request,
    )
