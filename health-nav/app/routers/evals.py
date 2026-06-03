from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException

from app.config import settings
from app.schemas.evals import (
    EvalImportPreviewRequest,
    EvalImportSummary,
    EvalResult,
    EvalRunStaticRequest,
)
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
